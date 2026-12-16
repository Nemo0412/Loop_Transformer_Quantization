"""Only Exp5 table cells. W4 and weighted KV are prepared once per model."""
import os,sys,json
from pathlib import Path
import common
from common import log
import torch
from loopquant import data,evals,kv,quant
from loopquant.models import LoopModel,MODELS,DATA
from seven_tables import CONFIG,NAMES,OUT,archive,read,save,file,missing,get
from gsm_prompt import build_prompt,extract_pred,extract_gold
from decode import generate
from plans import fit

@torch.inference_mode()
def balanced(lm):
    cal=data.wikitext(lm,'train',512,32)
    mod=dict(lm.linears)
    sites=lm.sites()
    tr={s[0]:torch.zeros(lm.T,device=lm.device) for s in sites}
    def collect(batch,fn):
        hooks=[]
        for s in batch:
            def pre(m,x,k=s[0]):
                fn(k,t,x[0].reshape(-1,x[0].shape[-1]).float())
            hooks.append(mod[s[0]].register_forward_pre_hook(pre))
        try:
            for j,ids in enumerate(cal.split(4)):
                h,ctx=lm.begin(ids.to(lm.device),j)
                for t in range(lm.T):
                    h=lm.loop(h,ctx,t)
        finally:
            for hook in hooks: hook.remove()
    collect(sites,lambda k,t,x:tr[k][t].add_(x.square().sum()))
    scale={k:(v.mean()/v.clamp_min(1e-30)).tolist() for k,v in tr.items()}
    out={}
    todo=list(sites)
    while todo:
        batch=[]; size=0
        while todo and size+4*mod[todo[0][0]].in_features**2<=12*2**30:
            s=todo.pop(0)
            batch.append(s)
            size+=4*mod[s[0]].in_features**2
        assert batch
        H={s[0]:torch.zeros((mod[s[0]].in_features,)*2,device=lm.device) for s in batch}
        collect(batch,lambda k,t,x:H[k].addmm_(x.T,x,alpha=scale[k][t]))
        for s in batch:
            W=torch.cat([mod[n].weight for n in s]).float()
            hi,dead,_=quant.factor(H.pop(s[0]))
            q=quant.gptq(W,hi,dead,4).bfloat16().cpu()
            out.update(zip(s,q.split([mod[n].out_features for n in s])))
            del W,hi,dead,q
        log('balanced weights',len(out),'/',len(mod))
    assert out.keys()==mod.keys()
    return out

def pattern(m,T):
    if T==4: return [4,3,3,2]
    if T==8: return [4,3,3,3,2,2,2,2]
    assert T==32
    k=8 if m.startswith('rllama') else 16
    return [4]+[2]*(k-1)+[0]*(32-k)

def prepare(lm,weight,planfile):
    m=lm.name
    if not weight.exists():
        q=balanced(lm)
        tmp=weight.with_suffix('.tmp')
        torch.save(q,tmp)
        tmp.replace(weight)
        del q
    if not planfile.exists():
        prior=archive(m,'exp9_bits')
        plans={}
        for i,b in [(7,pattern(m,lm.T)),(8,[4]*lm.T)]:
            if i==8 and not missing(m,'gsm'): continue
            for row in prior.get('rows',[]):
                if row['name']=='weighted, 4 layer groups' and row['pattern']==b:
                    plans[str(i)]={k:row[k] for k in ('avg_bits','plan','pattern')}
                    break
        wanted={str(i):b for i,b in [(7,pattern(m,lm.T)),(8,[4]*lm.T)] if str(i) not in plans and (i==7 or 8 in missing(m,'gsm'))}
        if wanted:
            log('fitting missing KV budgets',wanted)
            for row in fit(lm,prior,list(wanted.values())):
                plans[next(i for i,b in wanted.items() if row['pattern']==b)]=row
        save(planfile,plans)

def worker(m,stage,idx=None):
    torch.manual_seed(1234)
    folder=OUT/m
    folder.mkdir(parents=True,exist_ok=True)
    weight=folder/'bal_w4.pt'
    planfile=folder/'plans.json'
    if stage=='prep' and weight.exists() and planfile.exists():return
    if stage!='prep':
        todo=missing(m,stage)
        if idx is not None: todo=[int(idx)] if int(idx) in todo else []
        if not todo:return
    lm=LoopModel(m)
    lm.offload=False
    lm.variants['fp']={n:mod.weight.data for n,mod in lm.linears}
    T=lm.T
    if stage=='prep':
        prepare(lm,weight,planfile)
        return
    kb=pattern(m,T)
    hd=lm.m.config.head_dim
    late=2 if T==8 else max(1,T//8)
    alpha=None
    if any(i>=5 for i in todo):
        st=kv.StatsKV()
        cal=data.wikitext(lm,'train',512,8)
        with torch.inference_mode():
            for j in range(0,8,4):
                lm.rollout(cal[j:j+4].to(lm.device),'fp',seed=j,kv=st)
        alpha=st.alpha()
    if stage=='lam':
        items=data.lambada(lm,1000)
        assert len(items)==1000
        bs=4
    elif stage=='ppl':
        win=data.wikitext(lm,'test',1024,0)
        bs=1 if MODELS[m].get('small_batch') else 2
    else:
        items=data.gsm8k(200)
        assert len(items)==200
        bs={'huginn3.5b':4,'rllama1.4b':8,'loopedmoe8.8b':10}.get(m,4)
    loaded=None
    for i in todo:
        log(m,stage,i,NAMES[i])
        path=file(m,stage,i)
        sched='fp'
        if i:
            method='rtn' if i in (1,4) else 'bal'
            if method!=loaded:
                lm.use('fp')
                lm.drop_variant('lo','hi')
                if method=='rtn':
                    lm.add_variant('lo',{n:quant.rtn(w,4).bfloat16() for n,w in lm.variants['fp'].items()})
                else:
                    lm.add_variant('lo',torch.load(weight,map_location='cpu',weights_only=True))
                loaded=method
            sched='lo'
            if T>6 and i>=5:
                if 'hi' not in lm.variants:
                    lm.add_variant('hi',{n:quant.nested_high(w,lm.variants['lo'][n]).bfloat16() for n,w in lm.variants['fp'].items()})
                sched=['lo']*(T-late)+['hi']*late
        codec=None
        bits=16.
        if i==4:
            codec=lambda:kv.DirectKV([3]*T)
            bits=kv.avg_bits([3]*T,hd)
        elif i in (5,6):
            b=kb if i==5 else [4]*T
            codec=lambda:kv.DeltaKV(b,alpha)
            bits=kv.avg_bits(b,hd)
        elif i in (7,8):
            r=read(planfile)[str(i)]
            plan={(int(k[:-1]),k[-1]):v for k,v in r['plan'].items()}
            assert len(plan)==2*len(lm.blocks) and all(len(v)==T for v in plan.values())
            codec=lambda:kv.PlanKV(plan,alpha)
            bits=r['avg_bits']
        row=dict(model=m,T=T,config=NAMES[i],kv_avg_bits=bits,batch=bs,revision=(Path(DATA)/'models'/m/'revision').read_text().strip())
        if stage=='lam':
            hit=evals.lambada(lm,items,sched,kv=codec,bs=bs)
            row.update(lambada=float(hit.mean()),lambada_hits=hit.tolist())
            save(path,row)
            log(m,i,'LAMBADA',row['lambada'],len(hit))
        elif stage=='ppl':
            r=evals.ppl(lm,win,sched,kv=codec,bs=bs)
            row.update(ppl=r['ppl'],nll=r['nll'].tolist())
            save(path,row)
            log(m,i,'PPL',r['ppl'],len(win))
        else:
            prev,_=get(m,stage,i)
            hits=prev.get('hits',[])
            pred=prev.get('pred',[])
            for j in range(len(hits),len(items),bs):
                batch=items[j:j+bs]
                texts=generate(lm,[build_prompt(q) for q,g in batch],sched,codec,j)
                for (q,g),txt in zip(batch,texts,strict=True):
                    p=extract_pred(txt)
                    hits.append(int(p is not None and abs(float(p)-float(extract_gold(g)))<1e-6))
                    pred.append(str(p))
                row.update(hits=hits,pred=pred,gsm8k=sum(hits)/len(hits))
                save(path,row)
                log(m,i,'GSM8K',sum(hits),'/',len(hits))
if __name__=='__main__':
    worker(*sys.argv[1:])
