"""Paired patient-group bootstrap of supplementary validation experiments. No training/test tuning."""
import csv
import json
from pathlib import Path
import numpy as np
from src.malaria_data import SEED, write_csv


def read_rows(path):
    with Path(path).open(encoding='utf-8', newline='') as file:
        return list(csv.DictReader(file))


def paired_group_delta(groups, numerator_delta, denominator, *, repetitions=4000, seed=SEED):
    """Cell-weighted paired effect, percentile CI from whole conservative patient group resampling."""
    groups=np.asarray(groups); delta=np.asarray(numerator_delta,float); den=np.asarray(denominator,float)
    if not (len(groups)==len(delta)==len(den)) or not len(groups) or not np.isfinite(delta).all() or not np.isfinite(den).all() or (den<0).any() or den.sum()<=0:
        raise ValueError('Invalid paired observations')
    names,inv=np.unique(groups,return_inverse=True)
    if len(names)<2:
        raise ValueError('At least two independent groups required')
    num=np.bincount(inv,weights=delta); denom=np.bincount(inv,weights=den)
    sampled=np.random.default_rng(seed).integers(0,len(names),size=(repetitions,len(names)))
    n=num[sampled].sum(axis=1); d=denom[sampled].sum(axis=1)
    values=n[d>0]/d[d>0]
    return {'delta':float(delta.sum()/den.sum()),'ci_low':float(np.percentile(values,2.5)),
            'ci_high':float(np.percentile(values,97.5)), 'groups':len(names),'resamples_used':len(values)}


def summarize(root):
    root=Path(root); output=root/'results/research/summary'; output.mkdir(parents=True,exist_ok=True)
    a=read_rows(root/'results/research/sparse_denoising/sparse_validation_predictions.csv')
    b=read_rows(root/'results/research/spatial_attention/attention_validation_predictions.csv')
    key=lambda r:(r['path'],r['label'],r['group_id'])
    if len(a)!=4155 or list(map(key,a))!=list(map(key,b)):
        raise ValueError('Supplementary experiments must cover identical validation rows')
    y=np.array([int(r['label']) for r in a]); groups=[r['group_id'] for r in a]; ones=np.ones(len(y))
    rows=[]
    def add(comparison,metric,delta,den,scale=1,unit=''):
        s=paired_group_delta(groups,delta,den)
        for k in ('delta','ci_low','ci_high'): s[k]*=scale
        rows.append(dict(comparison=comparison,metric=metric,unit=unit,**s))
    def pred(rows,name): return np.array([float(r['probability_'+name])>=.5 for r in rows])
    def compare(rows,before,after,name):
        p,q=pred(rows,before),pred(rows,after)
        add(name,'accuracy',(q==y).astype(float)-(p==y),ones,100,'percentage points')
        add(name,'recall',(q.astype(float)-p)*y,y,100,'percentage points')
    compare(a,'noisy','sparse_denoised','Sparse AE vs noisy')
    compare(a,'ordinary_denoised','sparse_denoised','Sparse AE vs ordinary AE')
    compare(b,'control','attention','Spatial attention vs matched control')
    compare(b,'original','attention','Spatial attention vs original')
    for metric,scale,unit in [('mse',1,'MSE'),('psnr_db',1,'dB'),('ssim',1,'SSIM')]:
        values=lambda variant:np.array([float(r[variant+'_'+metric]) for r in a])
        add('Sparse AE vs ordinary AE',metric,values('sparse_denoised')-values('ordinary_denoised'),ones,scale,unit)
    exact=lambda variant:np.array([float(r[variant+'_near_zero_fraction']) for r in a])
    add('Sparse AE vs ordinary AE','near-zero fraction',exact('sparse')-exact('ordinary'),ones,100,'percentage points')
    write_csv(output/'paired_validation_effects.csv',rows,list(rows[0]))
    report={'n_validation':len(y),'groups':len(set(groups)),'bootstrap_repetitions':4000,'seed':SEED,
            'method':'Paired percentile bootstrap over conservative patient groups, cell-weighted effects (not independent cells).',
            'scope':'Exploratory validation comparisons; no new test-set inference; no formal significance claim.',
            'effects':rows,'latent_elements':8192,'input_elements':49152,'element_reduction_percent':100*(1-8192/49152),
            'latent_to_input_ratio':1/6}
    (output/'paired_validation_effects.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    chosen=[r for r in rows if r['metric'] in ('accuracy','recall')]
    fig,ax=plt.subplots(figsize=(9,5.5),layout='constrained')
    for i,r in enumerate(chosen):
        ax.plot([r['ci_low'],r['ci_high']],[i,i],color='#597895',lw=2)
        ax.scatter(r['delta'],i,color='#1f5b69',s=40,zorder=2)
    ax.axvline(0,color='#676767',ls='--',lw=1)
    ax.set(yticks=range(len(chosen)),yticklabels=[r['comparison']+' — '+r['metric'] for r in chosen],xlabel='Paired change (percentage points)',title='Exploratory patient-group bootstrap intervals (validation)')
    ax.invert_yaxis(); ax.grid(axis='x',alpha=.2)
    fig.savefig(output/'paired_validation_effects.png',dpi=170); plt.close(fig)
    return report

if __name__=='__main__':
    print(json.dumps(summarize(Path(__file__).resolve().parents[1]),indent=2))
