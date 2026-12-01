#!/usr/bin/env python3
"""Check the publication-level supporting summaries; recompute the clean-only repeat bootstrap."""
import argparse
import csv
import json
import math
import os
from pathlib import Path

# Small, fixed matrices; avoid oversubscribing machines with many logical cores.
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
os.environ.setdefault('OMP_NUM_THREADS', '2')
import numpy as np


DATA = Path(__file__).resolve().parent / 'data'
BOOTSTRAP_SEED = 19120261125
BOOTSTRAPS = 10000


def require(condition, what):
    if not condition:
        raise ValueError(what)


def read_csv(name):
    with (DATA/name).open(newline='', encoding='utf-8') as handle:
        return list(csv.DictReader(handle))


def read_json(name):
    return json.loads((DATA/name).read_text(encoding='utf-8'))


def check_availability():
    rows=read_csv('availability-by-criterion.csv')
    cols=('scheduled','normalized','raw','companion_only','any_finite')
    require(len(rows)==62, 'Expected 31 rows per condition')
    totals={}
    for cond in ('clean','fgsm'):
        local=[r for r in rows if r['condition']==cond]
        require(len({r['metric'] for r in local})==31, 'Metric roster mismatch')
        for r in local:
            s,n,raw,comp,finite=(int(r[k]) for k in cols)
            require(s==191100 and 0<=n<=raw<=finite<=s, 'Invalid criterion coverage')
            require(raw+comp==finite, 'Companion overlap or count mismatch')
            require(finite==(0 if r['metric']=='Focus' else s), 'Single-image coverage mismatch')
        counts={k:sum(int(r[k]) for r in local) for k in cols}
        irof=next(r for r in local if r['metric']=='IROF')
        counts['negative_signed_irof']=int(irof['raw'])-int(irof['normalized'])
        counts['not_applicable']=counts['scheduled']-counts['any_finite']
        totals[cond]=counts
    expect={'clean':[5924100,5396411,5397799,335201,5733000],
            'fgsm':[5924100,5030878,5137860,595140,5733000]}
    for cond,c in expect.items():
        require([totals[cond][k] for k in cols]==c, 'Published coverage mismatch')
    independent={r['condition']:int(r['additional_finite_keys']) for r in read_csv('companion-counts.csv')}
    require(independent=={c:totals[c]['companion_only'] for c in totals}, 'Independent aggregate companion count mismatch')
    pooled={k:sum(r[k] for r in totals.values()) for k in cols+('negative_signed_irof','not_applicable')}
    require(pooled['scheduled']==11848200 and pooled['any_finite']==11466000 and pooled['normalized']==10427289, 'Published pooled counts mismatch')
    require(pooled['companion_only']==930341 and pooled['not_applicable']==382200, 'Published companions/inapplicable mismatch')
    require(totals['clean']['negative_signed_irof']==1388 and totals['fgsm']['negative_signed_irof']==106982, 'Published signed IROF counts mismatch')
    rates={c:100*r['negative_signed_irof']/191100 for c,r in totals.items()}
    require(round(rates['clean'],2)==0.73 and round(rates['fgsm'],2)==55.98 and round(rates['fgsm']-rates['clean'],2)==55.26, 'Published signed IROF incidence mismatch')
    require(round(100*pooled['normalized']/pooled['any_finite'],2)==90.94, 'Published normalized coverage rate mismatch')
    return {'by_condition':totals,'pooled':pooled,'normalized_eligible_percent':100*pooled['normalized']/pooled['any_finite'],'signed_irof_percent':rates,'signed_irof_difference_pp':rates['fgsm']-rates['clean']}


def check_localization():
    rows=read_csv('localization-aggregate.csv')
    results={}
    expected={'AUC':(.609,.583,-2.57),'PointingGame':(.608,.572,-3.65),
              'RelevanceMassAccuracy':(.521,.503,-1.79),'RelevanceRankAccuracy':(.546,.525,-2.14),
              'TopKIntersection':(.637,.591,-4.60)}
    require(len(rows)==5 and {r['metric'] for r in rows}==set(expected), 'Localization roster mismatch')
    for r in rows:
        name=r['metric']
        clean_n,changed_n=int(r['clean_count']),int(r['perturbed_count'])
        require(clean_n==changed_n==191100,'Localization observations mismatch')
        a=float(r['clean_sum'])/clean_n;b=float(r['perturbed_sum'])/changed_n
        change=100*(b-a)
        require((round(a,3),round(b,3),round(change,2))==expected[name], f'Published localization row mismatch: {name}')
        lo,hi=float(r['published_change_ci95_low_pp']),float(r['published_change_ci95_high_pp'])
        require(lo<=change<=hi<0, 'Archived localization interval inconsistent')
        results[name]={'clean_mean':a,'perturbed_mean':b,'change_pp':change,'archived_ci95_pp':[lo,hi]}
    a=read_json('localization-coverage.json')
    require(a['metrics']==5 and a['conditions']==2, 'Localization design mismatch')
    require(a['target_class_count_per_metric_condition']==164892 and a['visible_object_count_per_metric_condition']==191100, 'Localization coverage mismatch')
    extra=a['visible_object_count_per_metric_condition']-a['target_class_count_per_metric_condition']
    require(extra==26208==a['extra_matching_class_per_metric_condition']+a['extra_different_or_unassigned_class_per_metric_condition'], 'Localization additional-case breakdown mismatch')
    require(a['extra_matching_class_per_metric_condition']==3822 and a['extra_different_or_unassigned_class_per_metric_condition']==22386,'Published additional-case counts mismatch')
    require(a['metrics']*a['conditions']*a['visible_object_count_per_metric_condition']==1911000,'Published pooled localization count mismatch')
    require(a['all_five_means_declined_excluding_full_frame'] is True,'Frozen full-frame sensitivity claim differs')
    return {'pooled_means':results,'coverage':a,'additional_per_metric_condition':extra,'total_visible_scores':1911000}


def check_focus():
    rows=read_csv('focus-coverage.csv')
    by={r['condition']:{k:int(r[k]) for k in ('scheduled','finite','zero_target','zero_positive')} for r in rows}
    expected={'clean':{'scheduled':191100,'finite':191052,'zero_target':264,'zero_positive':48},
              'perturbed':{'scheduled':191100,'finite':191048,'zero_target':280,'zero_positive':52}}
    require(by==expected, 'Focus coverage differs from published table')
    for r in by.values(): require(r['finite']+r['zero_positive']==r['scheduled'] and 0<=r['zero_target']<=r['finite'],'Inconsistent Focus counts')
    n=sum(r['finite'] for r in by.values()); scheduled=sum(r['scheduled'] for r in by.values()); zero=sum(r['zero_target'] for r in by.values())
    require(n==382100 and scheduled==382200 and zero==544,'Pooled Focus counts mismatch')
    require(round(100*n/scheduled,3)==99.974,'Published Focus coverage fraction differs')
    a=read_json('focus-published-examples.json')
    require(a['undefined_by_method']=={'FeatureAblation4x4':39,'GradCAM':61},'Undefined Focus counts mismatch')
    # A joint count is retained as a frozen aggregate; the marginal counts alone do not determine it.
    lower=n-191100; upper=min(r['finite'] for r in by.values())
    require(lower<=a['matched_finite_pairs']<=upper and a['matched_finite_pairs']==191033,'Archived Focus joint count inconsistent')
    for r in a['leading_methods_checkpoint_counts']:
        require(r['Lime4x4']==6 and r['FeatureAblation4x4']==1,'Published Focus leader count differs')
    e=a['printed_example']; delta=e['perturbed_mean']-e['clean_mean']
    require(e['matched_count']==2100 and (round(100*e['clean_mean'],2),round(100*e['perturbed_mean'],2),round(100*delta,2))==(62.04,61.78,-0.26),'Published Focus example mismatch')
    require(e['change_ci95_low']<=delta<=e['change_ci95_high'],'Archived Focus interval inconsistent')
    require((round(100*e['change_ci95_low'],2),round(100*e['change_ci95_high'],2))==(-.33,-.19),'Archived Focus interval mismatch')
    require((round(100*e['leave_one_source_out_min_change'],2),round(100*e['leave_one_source_out_max_change'],2))==(-.89,.02),'Archived Focus leave-one-source extrema mismatch')
    m=a['printed_leader_example']
    require((round(100*m['clean_mean'],2),round(100*m['perturbed_mean'],2))==(91.94,91.15),'Published MobileNetV2 example mismatch')
    return {'by_condition':by,'finite_total':n,'scheduled_total':scheduled,'zero_target_total':zero,'finite_percent':100*n/scheduled,'archived_examples':a,'printed_example_change_pp':100*delta}


def check_timing():
    rows=read_csv('timing-pooled-summary.csv')
    result={r['comparison']:{'mean_us':1000*float(r['mean_pair_ms']),'ci95_us':[1000*float(r['low_ms']),1000*float(r['high_ms'])]} for r in rows}
    require(len(result)==5,'Expected five pooled timing summaries')
    tv=result['direct_tv']['mean_us']; sup=result['thresholded_support']['mean_us']; ent=result['entropy']['mean_us']
    diffs=[result['thresholded_support_minus_direct_tv']['mean_us'],result['entropy_minus_direct_tv']['mean_us']]
    np.testing.assert_allclose(diffs,[sup-tv,ent-tv],rtol=0,atol=2e-11)
    require((round(tv,2),round(sup,2),round(ent,2),round(tv-sup,2),round(ent-tv,2))==(70.35,63.70,224.26,6.65,153.91),'Published CPU timing mismatch')
    for v in result.values(): require(v['ci95_us'][0]<=v['mean_us']<=v['ci95_us'][1],'Inconsistent archived interval')
    return result


def recompute_clean_repeat():
    summaries=read_csv('repeat-summary.csv'); rows=read_csv('repeat-quantiles.csv')
    quantiles={(r['condition'],r['key']):[float(r[k]) for k in ('p025','q1','median','q3','p975')] for r in rows}
    with np.load(DATA/'clean-repeat-cohort-averaged.npz',allow_pickle=False) as f:
        tv=f['observed_distance']; classes=f['anonymous_class_group']; methods=f['method'].astype(str); i,j=f['seed_pair_i'],f['seed_pair_j']
    require(tv.shape==(13,50,861) and tv.dtype==np.float64,'Clean repeat data shape/dtype mismatch')
    require(np.isfinite(tv).all() and (tv>=0).all() and (tv<=1+1e-12).all(),'Invalid clean repeat distances')
    require(np.array_equal(np.bincount(classes),np.full(10,5)) and len(methods)==len(set(methods.tolist()))==13,'Anonymous axis mismatch')
    ii,jj=np.triu_indices(42,1);require(np.array_equal(i,ii) and np.array_equal(j,jj),'Seed pair positions mismatch')
    # Exactly the paper's resampling design: resample entire seeds, weight distinct
    # seed pairs by the product of their counts, and resample images within class.
    rng=np.random.default_rng(BOOTSTRAP_SEED)
    seed_counts=rng.multinomial(42,np.full(42,1/42),size=BOOTSTRAPS)
    image_counts=np.zeros((BOOTSTRAPS,50),dtype=int)
    for group in np.unique(classes):
        idx=np.flatnonzero(classes==group)
        image_counts[:,idx]=rng.multinomial(5,np.full(5,.2),size=BOOTSTRAPS)
    require((seed_counts.sum(axis=1)==42).all() and (image_counts.sum(axis=1)==50).all(),'Invalid bootstrap counts')
    # tv already averages the seven fixed checkpoints; their weights never vary.
    data=np.ascontiguousarray(tv.transpose(2,0,1)).reshape(861,13*50)
    observed=tv.mean(axis=(1,2)); draws=np.empty((BOOTSTRAPS,13))
    for start in range(0,BOOTSTRAPS,160):
        block=slice(start,min(start+160,BOOTSTRAPS)); s=seed_counts[block].astype(float)
        weights=s[:,i]*s[:,j]; den=weights.sum(axis=1,keepdims=True)
        require((den>0).all(),'Invalid distinct-pair weights')
        per_image=((weights/den)@data).reshape(-1,13,50)
        draws[block]=np.einsum('rmi,ri->rm',per_image,image_counts[block]/50)
    for r in (0,22,9011):
        s=seed_counts[r]; pairweights=s[i]*s[j]
        for k in (0,int(np.argmax(observed))):
            literal=np.average(np.average(tv[k],axis=1,weights=pairweights),weights=image_counts[r])
            np.testing.assert_allclose(literal,draws[r,k],rtol=0,atol=1e-12)
    vals=np.quantile(draws,[.025,.25,.5,.75,.975],axis=0).T
    by_method={r['method']:r for r in summaries}; result={}
    require(len(by_method)==13 and len(quantiles)==26, 'Published figure summary mismatch')
    for k,method in enumerate(methods):
        archive=by_method[method]
        numbers=[int(archive[x]) for x in ('images','checkpoints','seeds','clean_pairs_per_image_checkpoint','clean_pairs_per_method','fgsm_pairs_per_method','bootstrap_replicates')]
        require(numbers==[50,7,42,math.comb(42,2),50*7*math.comb(42,2),50*7*42,BOOTSTRAPS],'Figure 3 sample counts mismatch')
        np.testing.assert_allclose(observed[k],float(archive['baseline_mean']),rtol=0,atol=1e-12)
        np.testing.assert_allclose(vals[k],quantiles[('baseline',method)],rtol=0,atol=1e-12)
        np.testing.assert_allclose(vals[k,[0,-1]],[float(archive['baseline_low']),float(archive['baseline_high'])],rtol=0,atol=1e-12)
        # The paired condition is only a published pooled figure summary; no individual observations are present.
        changed=quantiles[('fgsm',method)]
        require(sorted(changed)==changed and 0<=changed[0]<=changed[-1]<=1,'Archived paired quantiles inconsistent')
        np.testing.assert_allclose([changed[0],changed[-1]],[float(archive['fgsm_low']),float(archive['fgsm_high'])],rtol=0,atol=1e-12)
        result[method]={'clean_repeat_mean':float(observed[k]),'clean_repeat_quantiles':vals[k].tolist(),'archived_paired_mean':float(archive['fgsm_mean']),'archived_paired_quantiles':changed}
    require(round(result['Lime']['clean_repeat_mean']*100,2)==92.86 and round(result['SmoothGrad']['clean_repeat_mean']*100,2)==22.77,'Published clean repeat means mismatch')
    require({m for m,d in result.items() if d['clean_repeat_mean']==0}=={'DeepLift','IntegratedGradients','Saliency','InputXGradient','GradCAM','FeatureAblation4x4'},'Published identical-repeat roster mismatch')
    require(min(result,key=lambda m:result[m]['archived_paired_mean'])=='SmoothGrad' and max(result,key=lambda m:result[m]['archived_paired_mean'])=='Lime','Published aggregate range mismatch')
    require(round(result['SmoothGrad']['archived_paired_mean']*100,2)==3.25 and round(result['Lime']['archived_paired_mean']*100,2)==65.32,'Published aggregate extremes mismatch')
    w=read_csv('published-lime-interval-widths.csv')[0]
    seed_width=100*(float(w['seed_only_high'])-float(w['seed_only_low'])); crossed_width=100*(float(w['crossed_high'])-float(w['crossed_low']))
    require((round(seed_width,2),round(crossed_width,2))==(.44,3.02),'Published aggregate interval widths mismatch')
    return {'methods':result,'clean_repeat_pairs_per_method':50*7*math.comb(42,2),'paired_pairs_per_method':50*7*42,'archived_lime_interval_width_pp':[seed_width,crossed_width]}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,help='Optional directory for supporting-checks.json; stdout only otherwise.')
    args=parser.parse_args(argv)
    results={'scope':'aggregate consistency checks plus independent clean-repeat bootstrap',
             'availability':check_availability(),'localization':check_localization(),'focus':check_focus(),
             'timing':check_timing(),'repeat':recompute_clean_repeat(),
             'limitations':[
                 'Per-condition/criterion availability and companion counts are summed from frozen pooled counts, not reconstructed from individual observations.',
                 'Visible-object means and mean differences are recalculated from pooled score sums and counts; bootstrap intervals and full-frame exclusion conclusion are archived publication summaries.',
                 'Focus marginals and printed comparisons are checked from aggregate summaries; joint count, leader counts, crossed intervals and leave-one-source-out extrema are verified only for consistency and agreement with printed values.',
                 'CPU timing unit conversion and paired mean contrasts are recalculated from pooled summarized observations; intervals are archived, not resampled.',
                 'Clean-repeat means and all five quantiles are independently recomputed for each explainer. The paired condition of Figure 3, its quantiles and its interval-width comparisons are frozen pooled plot values, not recomputed from individual paired observations.',
                 'Original measurement acquisition, images, model weights, attribution maps and inputs are not part of this archive.'
             ]}
    content=json.dumps(results,indent=2,allow_nan=False)+'\n'
    if args.output:
        args.output.mkdir(parents=True,exist_ok=True)
        (args.output/'supporting-checks.json').write_text(content,encoding='utf-8')
    print(content,end='')


if __name__=='__main__':
    main()
