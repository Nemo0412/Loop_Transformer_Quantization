"""Exp9 weighted KV calibration for missing budgets only."""
import math,torch
from types import SimpleNamespace
from loopquant import data,kv
from common import log
import torch.nn.functional as F

def fit(lm,prior,missing):
    a=SimpleNamespace(model=lm.name,powers="m4",gradseq=16)
    T,hd,dev=lm.T,lm.m.config.head_dim,lm.device
    cal = data.wikitext(lm, "train", 512, a.gradseq)
    CH = (0, 2, 3, 4, 5, 6)


    class Probe(kv.StatsKV):
        """Predictor statistics, the quantizer's error ratio, and the squared gradient of the loss at every cache."""

        def __init__(self):
            super().__init__()
            self.g, self.q = {}, {}

        def code(self, x, layer, which):
            t = self.loop
            with torch.no_grad():
                super().code(x.detach(), layer, which)
                if t and self.al:
                    r = x.detach().float() - self.al[layer, which, t] * self.last[layer, which]
                else:
                    r = x.detach().float()
                self.last[layer, which] = x.detach().float()
                s = self.q.setdefault((layer, which, t), torch.zeros(len(CH) + 1, device=x.device))
                if t == 0 or self.al:
                    s[0] += r.pow(2).sum()
                    for i, b in enumerate(CH):
                        s[i + 1] += (kv.q_last(r, b) - r).pow(2).sum() if b else r.pow(2).sum()
            if x.requires_grad:
                def back(g, k=(layer, which, t)):
                    self.g[k] = self.g.get(k, 0) + g.float().pow(2).sum()

                x.register_hook(back)
            return x


    pr = Probe()
    pr.al, pr.last = None, {}
    with torch.inference_mode():
        for j in range(0, 8, 4):
            lm.rollout(cal[j:j + 4].to(dev), "fp", seed=j, kv=pr)
    alpha = pr.alpha()
    pr.al, pr.s, pr.q = alpha, kv.defaultdict(lambda: [0.0, 0.0, 0.0]), {}
    grad = any(p[0] != "m" and float(p) for p in a.powers.split(","))  # the backward pass is only needed for these
    for j in range(len(cal)):
        ids = cal[j:j + 1].to(dev)
        if not grad:
            with torch.inference_mode():
                lm.rollout(ids, "fp", seed=j, kv=pr)
            continue
        with torch.enable_grad():
            h, ctx = lm.begin(ids, j)
            h = h.detach().requires_grad_(True)
            for t in range(T):
                h = lm.loop(h, ctx, t, pr)
            h = lm.readout(h, ctx)
            loss = sum(F.cross_entropy(lm.m.lm_head(x).float().flatten(0, 1), y.flatten(), reduction="sum") for x, y in zip(h[:, :-1].split(128, 1), ids[:, 1:].split(128, 1)))
            loss.backward()
        del h, loss
    L = len(lm.blocks)
    stats = {}
    for l in range(L):
        for w in "kv":
            q = [pr.q[l, w, t].tolist() for t in range(T)]
            kap = [{b: sum(q[t][i + 1] for t in ts) / max(sum(q[t][0] for t in ts), 1e-30) for i, b in enumerate(CH)} for ts in ([0], range(1, T))]
            stats[l, w] = dict(G=[float(pr.g[l, w, t]) if grad else 1.0 for t in range(T)], R=[x[0] for x in q], A=[0.0] + [alpha[l, w, t] ** 2 for t in range(1, T)],
                               S=[q[0][0]] + [pr.s[l, w, t][2] for t in range(1, T)], kappa=kap)
    imp = None if not grad else {w: [sum(stats[l, w]["G"][t] * stats[l, w]["S"][t] for l in range(L)) for t in range(T)] for w in "kv"}  # damage of a fixed relative error
    res = dict(model=a.model, T=T, rows=[])
    if grad:
        tot = sum(map(sum, imp.values()))
        res["importance"] = {w: [x / tot for x in v] for w, v in imp.items()}
        log("gradient importance", {w: [round(x, 3) for x in v] for w, v in res["importance"].items()})
    del pr
    torch.cuda.empty_cache()


    class One(kv.KVHook):
        """Disturb one loop's K or V in some layers: 3-bit rounding, or (stale) only the prediction from the previous loop."""

        def __init__(self, t, w, layers, stale):
            super().__init__()
            self.t, self.w, self.layers, self.stale, self.e = t, w, layers, stale, 0.0

        def code(self, x, layer, which):
            if which != self.w or layer not in self.layers:
                return x
            if self.loop != self.t:
                if self.stale and self.loop == self.t - 1:
                    self.prev[layer] = x
                return x
            y = alpha[layer, which, self.t] * self.prev.pop(layer).float() if self.stale else kv.q_last(x.float(), 3)
            self.e += float((y - x.float()).pow(2).sum() / x.float().pow(2).sum())
            return y.type_as(x)


    @torch.inference_mode()
    def measure(groups, stale, n=8):
        """w[group][K/V][loop] = KL(BF16 || one part quantized) per unit of relative error, on training text."""
        logp = lambda h: F.log_softmax(lm.m.lm_head(h[0, 1:]).float(), -1)
        seqs = [(cal[j:j + 1].to(dev), j) for j in range(n)]
        ref = [logp(lm.readout(*run(ids, j, None))) for ids, j in seqs]
        ts = list(range(T)) if T <= 8 else sorted({0, 1, 3, 7, 15, 19, 23, 27, 29, 30, 31})
        ts = ts[1:] if stale else ts
        out = {}
        for g, layers in enumerate(groups):
            for w in "kv":
                y = []
                for t in ts:
                    kl = e = 0
                    for (ids, j), r in zip(seqs, ref):
                        o = One(t, w, layers, stale)
                        q = logp(lm.readout(*run(ids, j, o)))
                        kl, e = kl + float((r.exp() * (r - q)).sum(-1).mean()), e + o.e
                    y.append(math.log(max(kl, 1e-9) / e))
                out[g, w] = [math.exp(y[i] if u <= ts[i] else y[i] + (y[i + 1] - y[i]) * (u - ts[i]) / (ts[i + 1] - ts[i])) for u in range(T) for i in [max([i for i, t in enumerate(ts) if t <= u], default=0)]]
        return out


    def run(ids, seed, hook):
        h, ctx = lm.begin(ids, seed)
        for t in range(T):
            h = lm.loop(h, ctx, t, hook if hook is not None else kv.KVHook())
        return h, ctx


    W, W0 = {}, {}
    for n in sorted({int(p[1:]) for p in a.powers.split(",") if p[0] == "m"}):
        groups = [set(range(L * g // n, L * (g + 1) // n)) for g in range(n)]
        if str(n) in prior.get("measured",{}):
            W[n],W0[n]=[{(int(k[:-1]),k[-1]):v for k,v in prior[key][str(n)].items()} for key in ("measured","measured_stale")]
        else:
            W[n], W0[n] = measure(groups, False), measure(groups, True)
    for (l,w),x in stats.items():
        g=next(g for g in range(n) if l<L*(g+1)//n)
        x["W"],x["W0"]=W[n][g,w],W0[n][g,w]
    for bits in missing:
        plan,avg=kv.plan_bits(stats,kv.avg_bits(bits,hd),hd,CH,power=None)
        yield dict(pattern=bits,avg_bits=avg,plan={f"{l}{w}":list(plan[l,w]) for l,w in plan})
