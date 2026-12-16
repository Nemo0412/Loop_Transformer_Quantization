"""CPU report. Leave one checkpoint out. Test data are used only for reporting."""
import csv,json,sys
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import common
from exp11_policy import read_grid
from loopquant.evals import paired_ci

def corr(x,y):
    def one(a,b):
        return np.corrcoef(a,b)[0,1] if np.ptp(a) and np.ptp(b) else np.nan
    return np.array([one(x,y),one(rankdata(x),rankdata(y))])

def stats(x,y,blocks):
    x,y=np.asarray(x),np.asarray(y)
    r=corr(x,y)
    groups=[np.flatnonzero(np.asarray(blocks)==g) for g in sorted(set(blocks))]
    rng=np.random.default_rng(123)
    samples=[]
    for _ in range(500):
        i=np.concatenate([groups[j] for j in rng.integers(len(groups),size=len(groups))])
        samples.append(corr(x[i],y[i]))
    out=dict(n=len(x),clusters=len(groups))
    for j,k in enumerate(['pearson','spearman']):
        v=np.array(samples)[:,j]
        ok=v[np.isfinite(v)]
        lo,hi=np.percentile(ok,[2.5,97.5]) if len(ok) else (np.nan,np.nan)
        out.update({k:r[j],k+'_lo':lo,k+'_hi':hi})
    n=max(1,int(np.ceil(len(x)*.1)))
    out['top10pct_overlap']=len(set(np.argsort(-x)[:n])&set(np.argsort(-y)[:n]))/n if np.ptp(x) and np.ptp(y) else np.nan
    return out

def write(out,name,rows):
    if not rows:
        return
    with (out/f'{name}.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)

def legacy(d):
    load=lambda f:json.loads((d/(f+'.json')).read_text())
    s=load('exp3_schedule_rtn_w4')
    t=s['T']
    a=load('exp1_T'+str(t))
    c=a['single'][0]['curve']
    u=next(r for r in s['rows'] if r['kind']=='uniform' and r['read_bits']==5)
    late=next(r for r in s['rows'] if r['hi']==list(range(t-t//4+1,t+1)))
    delta=[r for r in load('exp4_kv')['rows'] if r['kind']=='delta']
    z=min(delta,key=lambda r:abs(r['avg_bits']-3.2))
    return dict(model=d.name,T=t,drift=a['drift'][-1],retention=c[-1]/c[0],
                residual=np.mean([v[-1] for v in a['kv_alpha_delta'].values()]),
                near3_bits=z['avg_bits'],near3_loss=z['dnll'][0],
                min_bits=min((r['avg_bits'] for r in delta if r['dnll'][0]<.05),default=np.nan),
                late_gain=u['dnll'][0]-late['dnll'][0])

def ridge_fit(x,y,target):
    mu=x.mean(0)
    sd=x.std(0).clip(1e-8)
    z=(x-mu)/sd
    return (target-mu)/sd@np.linalg.solve(z.T@z+np.eye(z.shape[1]),z.T@(y-y.mean()))+y.mean()

def features(r):
    return np.log1p(np.maximum(0,[r[k] for k in ['kl','nmse','retention','drift','final','flip']])*1e5)

def main(root):
    out=root/'report11'
    out.mkdir(exist_ok=True)
    sites,summary,models,plans,picks,full=[],[],[],[],[],[]
    for d in sorted(root.iterdir()):
        if (d/'exp4_kv.json').exists() and (d/'exp3_schedule_rtn_w4.json').exists():
            models.append(legacy(d))
        if d.name in ('think14','think26') and (d/'exp9_bits.json').exists():
            pick=json.loads((d/'exp9_bits_pick.json').read_text())['rows']
            test=json.loads((d/'exp9_bits.json').read_text())['rows']
            for b in sorted(set(r['budget'] for r in pick)):
                best=min((r for r in pick if r['budget']==b),key=lambda r:r['dnll'][0])
                measured=next(r for r in test if r['budget']==b and r['name']==best['name'])
                assert measured['plan']==best['plan'], 'Train/test plan mismatch'
                picks.append(dict(model=d.name,budget=b,selected=best['name'],train=best['dnll'][0],
                                  test=measured['dnll'][0],vs_hand=measured['vs_hand'][0]))
        for fname in ['exp5_combined','exp5_gsm8k','exp5_gsm8k_all']:
            if (d/(fname+'.json')).exists():
                for r in json.loads((d/(fname+'.json')).read_text())['rows']:
                    full.append(dict(model=d.name,experiment=fname,**{k:v for k,v in r.items() if k not in ('nll','hits','lambada_hits')}))
        folder=d/'exp10'
        if not (folder/'meta.json').exists():
            continue
        meta,x=read_grid(folder,'train')
        _,y=read_grid(folder,'validation')
        for (k,l,t),v in x.items():
            target=y[k,l,t]
            row=dict(model=d.name,kind=k,layer=l,loop=t,**v,val_kl=target['kl'],val_dnll=target['dnll'])
            if k=='w4':
                row['gain']=target['dnll']-y['w8',l,t]['dnll']
            sites.append(row)
        for metric in ['kl','dnll','retention','flip','nmse','final']:
            fig,axs=plt.subplots(2,4,figsize=(14,8),layout='constrained')
            for ax,k in zip(axs.flat,['w3','w4','w5','w8','k3','v3','k0','v0']):
                a=np.full((len(meta['groups']),meta['T']),np.nan)
                for (kind,l,t),v in y.items():
                    if kind==k:
                        a[l,t]=v[metric]
                im=ax.imshow(a,aspect='auto',interpolation='nearest',cmap='viridis')
                ax.set_title(k)
                ax.set_xlabel('Loop (0-based)')
                ax.set_ylabel('Layer (adapter last if present)')
                fig.colorbar(im,ax=ax)
            fig.suptitle(d.name+' validation / '+metric+' / independent color scales')
            fig.savefig(out/f'{d.name}_{metric}.png',dpi=150)
            plt.close(fig)
        f=d/'exp11_policy.json'
        if f.exists():
            rows=json.loads(f.read_text())['rows']
            for task in ['weight','kv']:
                choices=[r for r in rows if r['task']==task]
                best=min(choices,key=lambda r:r['dnll'][0])
                base=next(r for r in choices if r['name']==('uniform' if task=='weight' else 'early'))
                for r in choices:
                    diff,low,high=paired_ci(r['nll'],base['nll'])
                    plans.append(dict(model=d.name,task=task,policy=r['name'],bits=r['avg_bits'],dnll=r['dnll'][0],
                                      best_test=best['name'],regret=r['dnll'][0]-best['dnll'][0],baseline=base['name'],
                                      vs_base=diff,lo=low,hi=high))
    for name in sorted({r['model'] for r in sites}):
        for k in sorted({r['kind'] for r in sites}):
            group=[r for r in sites if r['kind']==k]
            test=[r for r in group if r['model']==name]
            train=[r for r in group if r['model']!=name]
            if not test:
                continue
            if train:
                pred=ridge_fit(np.array(list(map(features,train))),np.array([r['val_dnll'] for r in train]),np.array(list(map(features,test))))
                for r,p in zip(test,pred):
                    r['lomo']=p
            pairs=[('kl','val_dnll'),('kl','val_kl'),('nmse','val_dnll'),('final','val_dnll'),('lomo','val_dnll'),
                   ('residual','val_dnll'),('grad','kl'),('kl','gain')]
            for key,target in pairs:
                if key in test[0] and target in test[0]:
                    summary.append(dict(model=name,kind=k,x=key,y=target,**stats([r[key] for r in test],[r[target] for r in test],[r['layer'] for r in test])))
    # Candidate transfer: fit only on OTHER checkpoints, select before using held-out test labels.
    transfer=[]
    for name in sorted({r['model'] for r in sites if 'lomo' in r}):
        f=root/name/'exp11_policy.json'
        if not f.exists():
            continue
        subset=[r for r in sites if r['model']==name]
        for task in ['weight','kv']:
            choices=[r for r in json.loads(f.read_text())['rows'] if r['task']==task]
            def proxy(r):
                if task=='weight':
                    return sum(s['lomo'] for s in subset if s['kind']=={'lo':'w4','hi':'w8','w5':'w5'}[r['plan'][s['loop']]])
                # Predict damage of extra 2-bit slots from transferred direct-3 sensitivity and residual.
                return sum(s['lomo']*s['residual'] for s in subset if s['kind'] in ('k3','v3')
                           and r['plan'][str(s['layer'])+s['kind'][0]][s['loop']]==2)
            selected=min(choices,key=proxy)
            best=min(choices,key=lambda r:r['dnll'][0])
            transfer.append(dict(model=name,task=task,source_models=','.join(sorted({r['model'] for r in sites}-{name})),
                                 selected=selected['name'],test_loss=selected['dnll'][0],best_test=best['name'],
                                 regret=selected['dnll'][0]-best['dnll'][0]))
    write(out,'transfer',transfer)
    if len(models)>1:
        for key,target in [('drift','min_bits'),('residual','near3_loss'),('retention','late_gain')]:
            use=[r for r in models if np.isfinite(r[target])]
            if len(use)>1:
                summary.append(dict(model='across_checkpoints',kind='descriptive',x=key,y=target,**stats([r[key] for r in use],[r[target] for r in use],[r['model'] for r in use])))
    for name,rows in [('heldout_pick',picks),('sites',sites),('correlations',summary),('model_dynamics',models),('policies',plans),('evaluation',full)]:
        write(out,name,rows)
        print(name,len(rows))
if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else common.ROOT/'results')
