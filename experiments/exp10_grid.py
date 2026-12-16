"""Single-site interventions. All positions are zero based. Cache baseline loop has no predecessor."""
import json
import common
import torch
import torch.nn.functional as F
from loopquant import data, kv, quant
from loopquant.models import LoopModel

WEIGHTS = ('w4','w3','w5','w8')
EPS = 1e-30

def ratio(x,y):
    return float(x.float().norm()/y.float().norm().clamp_min(EPS))

class Probe(kv.KVHook):
    def __init__(self,l,t,kind,alpha):
        super().__init__()
        self.l,self.t,self.kind,self.alpha=l,t,kind,alpha
        self.hit=0

    def code(self,x,layer,which):
        if layer!=self.l or which!=self.kind[0]:
            return x
        if self.loop==self.t-1:
            self.previous=x.float()
        if self.loop!=self.t:
            return x
        self.hit+=1
        a=x.float()
        p=self.alpha[layer,which,self.t]*self.previous if self.t else torch.zeros_like(a)
        self.residual=ratio(a-p,a)**2
        y=(p if self.kind[1]=='0' else kv.q_last(a,3)).to(x.dtype)
        self.mse=float((a-y.float()).square().mean())
        self.nmse=ratio(a-y.float(),a)**2
        return y

class Grad(kv.KVHook):
    def __init__(self):
        super().__init__()
        self.g={}
    def code(self,x,layer,which):
        key=(layer,self.loop,which)
        energy=x.detach().float().square().mean()
        def collect(g):
            self.g[key]=float(g.float().square().sum()*energy)
        x.register_hook(collect)
        return x

def gradients(lm,ids,seed):
    hook=Grad()
    h,c=lm.begin(ids,seed)
    h=h.detach().requires_grad_(True)
    for t in range(lm.T):
        h=lm.loop(h,c,t,hook)
    z=lm.readout(h,c)
    loss=sum(F.cross_entropy(lm.m.lm_head(a).flatten(0,1).float(),b.flatten(),reduction='sum')
             for a,b in zip(z[:,:-1].split(64,1),ids[:,1:].split(64,1)))
    loss.backward()
    return hook.g

@torch.no_grad()
def reference(lm,ids,seed):
    h,c=lm.begin(ids,seed)
    hs=[h]
    for t in range(lm.T):
        hs.append(lm.loop(hs[-1],c,t,kv.KVHook()))
    return ids,c,hs,lm.readout(hs[-1],c)

@torch.no_grad()
def compare(lm,ids,ref,out):
    totals=torch.zeros(3,device=ids.device,dtype=torch.float64)
    for u,v,y in zip(ref[:,:-1].split(64,1),out[:,:-1].split(64,1),ids[:,1:].split(64,1)):
        p,q=[F.log_softmax(lm.m.lm_head(x).float(),-1) for x in (u,v)]
        diff=p-q
        totals+=torch.stack([diff.gather(-1,y.unsqueeze(-1)).sum(),(p.exp()*diff).sum(),
                             (p.argmax(-1)!=q.argmax(-1)).sum()])
    return (totals/ids[:,1:].numel()).tolist()

def variants(lm,g):
    pairs=[(m,m.weight.data) for n,m in lm.linears if n.split('.')[0]==g]
    if not pairs:
        raise RuntimeError(g)
    for kind in WEIGHTS:
        vals=[]
        for m,x in pairs:
            lo=quant.rtn(x,4 if kind=='w8' else int(kind[1])).to(x.dtype)
            vals.append(quant.nested_high(x,lo).to(x.dtype) if kind=='w8' else lo)
        sse=sum(float((y.float()-x.float()).square().sum()) for (_,x),y in zip(pairs,vals))
        yield kind,pairs,vals,sse/sum(x.numel() for _,x in pairs),sse/max(EPS,sum(float(x.float().square().sum()) for _,x in pairs))

@torch.no_grad()
def intervene(lm,ref,l,t,kind,alpha,patch=None):
    ids,c,hs,base=ref
    hook=Probe(l,t,kind,alpha) if patch is None else kv.KVHook()
    # The only changed operator is in loop t. Start with the clean prefix.
    start=t-1 if t and patch is None else t
    h=hs[start]
    if start<t:
        h=lm.loop(h,c,start,hook)
    try:
        if patch:
            pairs,vals,mse,nmse=patch
            for (m,_),y in zip(pairs,vals):
                m.weight.data=y
        h=lm.loop(h,c,t,hook)
    finally:
        if patch:
            for m,x in pairs:
                m.weight.data=x
    if not patch:
        if hook.hit!=1:
            raise RuntimeError(f'Expected one KV intervention, got {hook.hit} at {l},{t},{kind}')
        mse,nmse=hook.mse,hook.nmse
    first=ratio(h.float()-hs[t+1].float(),hs[t+1])
    for j in range(t+1,lm.T):
        h=lm.loop(h,c,j,kv.KVHook())
    final=ratio(h.float()-hs[-1].float(),hs[-1])
    dnll,kl,flip=compare(lm,ids,base,lm.readout(h,c))
    r=dict(mse=mse,nmse=nmse,immediate=first,final=final,retention=final/first if first else 0.,
           dnll=dnll,kl=kl,flip=flip,drift=ratio(hs[t+1].float()-hs[t].float(),hs[t+1]))
    if not patch:
        r['residual']=hook.residual
    return r

def grid(lm,refs,alpha,grads,folder,smoke=False):
    folder.mkdir(parents=True,exist_ok=True)
    for gi,(g,mod) in enumerate(lm.groups):
        dst=folder/f'{g}.json'
        if dst.exists() and not smoke:
            continue
        l=next((i for i,b in enumerate(lm.blocks) if b is mod),-1)
        rows=[]
        def record(t,kind,patch=None):
            values=[intervene(lm,r,l,t,kind,alpha,patch) for r in refs]
            if grads and patch is None:
                for v,grad in zip(values,grads):
                    v['grad']=grad[l,t,kind[0]]
            rows.append(dict(layer=l,group=g,loop=t,kind=kind,windows=values))
        ts=[0,lm.T-1] if smoke else range(lm.T)
        for kind,*patch in variants(lm,g):
            for t in ts:
                record(t,kind,patch)
        if l>=0:
            for t in ts:
                for k in ('k3','v3','k0','v0'):
                    if t or k[1]!='0':
                        record(t,k)
        tmp=dst.with_suffix('.tmp')
        tmp.write_text(json.dumps(rows,allow_nan=False))
        tmp.replace(dst)
        common.log(folder.name,g,len(rows),'cells')
        if smoke:
            break

def main():
    a=common.args(windows=8,seq=512,smoke=0)
    lm=LoopModel(a.model)
    loc=common.ROOT/'results'/a.model/('smoke_grid' if a.smoke else 'exp10')
    loc.mkdir(parents=True,exist_ok=True)
    cfg=dict(model=a.model,T=lm.T,groups=[g for g,_ in lm.groups],layers=len(lm.blocks),
             windows=a.windows,seq=a.seq,smoke=a.smoke,version=1)
    f=loc/'meta.json'
    if f.exists() and json.loads(f.read_text())!=cfg:
        raise ValueError('Incompatible exp10 directory. Choose a fresh run directory.')
    f.write_text(json.dumps(cfg))
    cal=data.wikitext(lm,'train',a.seq,2*a.windows)
    st=kv.StatsKV()
    with torch.no_grad():
        for j,x in enumerate(cal[::2]):
            lm.rollout(x[None].to(lm.device),seed=j,kv=st)
    alpha=st.alpha()
    for split,xs in [('train',cal[1::2]),('validation',data.wikitext(lm,'validation',a.seq,a.windows))]:
        batch=[x[None].to(lm.device) for x in xs]
        assert len(batch)==a.windows
        grads=[gradients(lm,x,j) for j,x in enumerate(batch)] if split=='train' else []
        refs=[reference(lm,x,j) for j,x in enumerate(batch)]
        grid(lm,refs,alpha,grads,loc/split,bool(a.smoke))
        del refs
    if a.smoke:
        x=batch[0]
        with torch.no_grad():
            def trace(fn):
                states=[]
                handle=lm.m.model.norm.register_forward_hook(lambda m,inputs,out: states.append(out.detach()))
                try:
                    logits=fn().float()
                finally:
                    handle.remove()
                assert len(states)==lm.T, (len(states),lm.T)
                return logits,states
            official,base=trace(lambda: lm.m(input_ids=x,use_cache=False,exit_at_step=lm.T-1).logits)
            metrics={}
            for label,hook in [('plain',None),('identity_kv',kv.KVHook())]:
                z,hs=trace(lambda: lm.m.lm_head(lm.rollout(x,kv=hook)[0]))
                metrics[label]=dict(logits=ratio(official-z,official),
                    loops=[ratio(a.float()-b.float(),a) for a,b in zip(base,hs)],
                    flip=float((official.argmax(-1)!=z.argmax(-1)).float().mean()))
                common.log('native vs wrapper',label,metrics[label])
            (loc/'parity.json').write_text(json.dumps(metrics,indent=2))
            if not all(r['logits']<0.015 for r in metrics.values()):
                raise RuntimeError('Wrapper mismatch, see smoke_grid/parity.json')
if __name__=='__main__':
    main()
