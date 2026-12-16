"""Predict on train only, then measure fixed-budget policies on held-out test text."""
import json
import itertools
import numpy as np
import torch
import common
from loopquant import kv,quant,evals,data
from loopquant.models import LoopModel

def read_grid(folder,split):
    meta=json.loads((folder/'meta.json').read_text())
    rows={}
    for g in meta['groups']:
        for r in json.loads((folder/split/f'{g}.json').read_text()):
            v=r['windows']
            assert len(v)==meta['windows']
            rows[r['kind'],r['layer'],r['loop']]={k:float(np.mean([x[k] for x in v])) for k in v[0]}
    n,T=meta['layers'],meta['T']
    assert len(rows)==4*len(meta['groups'])*T+n*(4*T-2)
    return meta,rows

def policies(meta,rows):
    T,L=meta['T'],meta['layers']
    if T%4:
        raise ValueError('These equal-budget schedules require T divisible by 4')
    rng=np.random.default_rng(42)
    gain=np.array([sum(rows['w4',l,t]['kl']-rows['w8',l,t]['kl'] for l in range(L)) for t in range(T)])
    if len(meta['groups'])>L:
        gain+=np.array([rows['w4',-1,t]['kl']-rows['w8',-1,t]['kl'] for t in range(T)])
    k=T//4
    def schedule(indices):
        return ['hi' if t in indices else 'lo' for t in range(T)]
    weights={'uniform':['w5']*T,'early':schedule(range(k)),'late':schedule(range(T-k,T)),
             'profile':schedule(np.argsort(-gain)[:k]),'random':schedule(rng.choice(T,k,replace=False))}
    # Decide between uniform and the best nested placement using isolated KL only.
    def cost(s):
        return sum(x['kl'] for (kind,l,t),x in rows.items()
                   if kind=={'lo':'w4','hi':'w8','w5':'w5'}[s[t]])
    weights['profile_select']=min([weights['uniform'],weights['profile']],key=cost)
    if T<=8:
        for i,c in enumerate(itertools.combinations(range(T),k)):
            weights['subset'+str(i)]=schedule(c)
    else:
        for i in range(8):
            weights['subset'+str(i)]=schedule(rng.choice(T,k,replace=False))
    # Keep the first plane at four bits. Half of later cells get 2 bits, the other half get 3.
    cells=[(l,w,t) for l in range(L) for w in 'kv' for t in range(1,T)]
    def scores(l,w,t):
        x=rows[w+'3',l,t]
        return [x['residual'],x['kl']*x['residual'],x['grad']*x['residual'],
                rows[w+'0',l,t]['kl'], -t,t,rng.random()]
    scores=np.array([scores(*c) for c in cells])
    plans={}
    for j,name in enumerate(['residual','profile','gradient','stale','early','late','random']):
        plan={(l,w):[4]+[2]*(T-1) for l in range(L) for w in 'kv'}
        for i in np.argsort(-scores[:,j],kind='stable')[:len(cells)//2]:
            l,w,t=cells[i]
            plan[l,w][t]=3
        plans[name]=plan
    return weights,plans

@torch.inference_mode()
def main():
    a=common.args(windows=64,seq=1024)
    meta,rows=read_grid(common.ROOT/'results'/a.model/'exp10','train')
    weights,plans=policies(meta,rows)
    lm=LoopModel(a.model)
    assert lm.T==meta['T'] and len(lm.blocks)==meta['layers']
    win=data.wikitext(lm,'test',a.seq,a.windows)
    base=evals.ppl(lm,win,bs=1)
    result=dict(model=a.model,T=lm.T,windows=len(win),fp=base,rows=[])
    def report(task,name,plan,mean,r):
        result['rows'].append(dict(task=task,name=name,plan=plan,avg_bits=mean,nll=r['nll'],
                              dnll=evals.paired_ci(r['nll'],base['nll'])))
        common.save(a.model,'exp11_policy',result)
        common.log(task,name,result['rows'][-1]['dnll'])
    st=kv.StatsKV()
    for j,x in enumerate(data.wikitext(lm,'train',meta['seq'],2*meta['windows'])[::2]):
        lm.rollout(x[None].to(lm.device),seed=j,kv=st)
    alpha=st.alpha()
    for name,plan in plans.items():
        r=evals.ppl(lm,win,kv=lambda: kv.PlanKV(plan,alpha),bs=1)
        report('kv',name,{str(l)+w:s for (l,w),s in plan.items()},
               np.mean([kv.avg_bits(s,lm.m.config.head_dim) for s in plan.values()]),r)
    fp=lm.variants['fp']
    for b,label in [(4,'lo'),(5,'w5')]:
        lm.add_variant(label,{n:quant.rtn(x.to(lm.device),b).bfloat16().cpu() for n,x in fp.items()})
    lm.add_variant('hi',{n:quant.nested_high(x.to(lm.device),lm.variants['lo'][n].to(lm.device)).cpu() for n,x in fp.items()})
    seen={}
    for name,s in weights.items():
        if tuple(s) not in seen:
            seen[tuple(s)]=evals.ppl(lm,win,s,bs=1)
        report('weight',name,s,5,seen[tuple(s)])
if __name__=='__main__':
    main()
