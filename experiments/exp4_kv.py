"""Exp 4. K/V caches of a looped model are T planes of nearly the same thing: code the difference.

Weights stay BF16 here, so every change in perplexity comes from the cache.
"""
import common
from common import log

a = common.args(windows=64, seq=1024, lambada=500)

import torch  # noqa: E402

from loopquant import data, evals, kv  # noqa: E402
from loopquant.models import MODELS, LoopModel  # noqa: E402

lm = LoopModel(a.model)
T = lm.T
win = data.wikitext(lm, "test", a.seq, a.windows)
lam = data.lambada(lm, a.lambada)
bs, lbs = (1, 4) if MODELS[a.model].get("small_batch") else (2, 8)
hd = lm.m.config.head_dim
res = dict(model=a.model, T=T, head_dim=hd, windows=len(win), rows=[])

st = kv.StatsKV()
cal = data.wikitext(lm, "train", 512, 8)
with torch.inference_mode():
    for j in range(0, 8, 4):
        lm.rollout(cal[j:j + 4].to(lm.device), "fp", seed=j, kv=st)
alpha = st.alpha()
res["alpha"] = {f"{w}": [sum(alpha[l, w, t] for l in range(len(lm.blocks))) / len(lm.blocks) for t in range(1, T)] for w in "kv"}


class Nmse(kv.KVHook):
    """Cache error per loop on the FP trajectory: direct vs delta at the same bits."""

    def __init__(self, inner):
        super().__init__()
        self.inner, self.n, self.d = inner, torch.zeros(T), torch.zeros(T)

    def code(self, x, layer, which):
        self.inner.loop = self.loop
        y = self.inner.code(x, layer, which).float()
        self.n[self.loop] += float((y - x.float()).pow(2).sum())
        self.d[self.loop] += float(x.float().pow(2).sum())
        return x


with torch.inference_mode():
    res["nmse"] = {}
    ids = win[:2, :512].to(lm.device)
    for b in (2, 3, 4):
        for nm, f in (("direct", kv.DirectKV([b] * T)), ("delta", kv.DeltaKV([max(b, 4)] + [b] * (T - 1), alpha))):
            h = Nmse(f)
            lm.rollout(ids, "fp", kv=h)
            res["nmse"][f"{nm}{b}"] = (h.n / h.d).tolist()
            f.prev.clear()
    log("nmse", {k: [round(x, 4) for x in v[:6]] for k, v in res["nmse"].items()})

base = evals.ppl(lm, win, bs=bs)
base["lambada"] = evals.lambada(lm, lam, bs=lbs)
res["fp"] = base
log(f"BF16 ppl {base['ppl']:.3f} lambada {base['lambada'].mean():.3f}")

KS = (4, 8, 12, 16) if T >= 32 else (2, 3, 4, 6)  # loops that still store something
cfg = [("direct", [b] * T) for b in (4, 3, 2)]
if T <= 6:
    cfg += [("delta", x) for x in ([4, 4, 4, 4], [4, 3, 3, 3], [4, 3, 3, 2], [4, 3, 2, 2], [4, 2, 2, 2], [3, 3, 3, 3], [3, 2, 2, 2], [2, 2, 2, 2], [4, 3, 2, 0])]
    cfg += [("reuse", (k, 4)) for k in (1, 2, 3)]
else:
    cfg += [("delta", [4] + [3] * (T - 1)), ("delta", [4] + [2] * (T - 1)), ("delta", [2] * T)]
    cfg += [("delta", [4] + [2] * (k - 1) + [0] * (T - k)) for k in KS]
    cfg += [("delta", [4] + [3] * (k - 1) + [0] * (T - k)) for k in KS[1::2]]
    cfg += [("reuse", (k, 4)) for k in (KS[0], KS[1], KS[-1])]
old = common.resume(a.model, "exp4_kv")
for kind, x in cfg:
    if kind == "reuse":
        fac, per = (lambda: kv.ReuseKV(*x)), [x[1]] * x[0] + [0] * (T - x[0])
    else:
        per = x
        fac = (lambda: kv.DirectKV(x)) if kind == "direct" else (lambda: kv.DeltaKV(x, alpha))
    hit = [r for r in old if (r["kind"], r["bits"]) == (kind, per) and len(r["nll"]) == len(win)]
    if hit:
        res["rows"].append(hit[0])
        common.save(a.model, "exp4_kv", res)
        continue
    r = evals.ppl(lm, win, kv=fac, bs=bs)
    r["lambada"] = evals.lambada(lm, lam, kv=fac, bs=lbs)
    d = evals.paired_ci(r["nll"], base["nll"])
    ab = kv.avg_bits(per, hd)
    res["rows"].append(dict(kind=kind, bits=per, avg_bits=ab, ppl=r["ppl"], dnll=d, lambada=r["lambada"].mean(), nll=r["nll"]))
    log(f"{kind:6s} {str(per if T <= 6 else per[:17]):58s} avg {ab:.2f} b  ppl {r['ppl']:.3f} dNLL {d[0]:+.4f} lambada {r['lambada'].mean():.3f}")
    common.save(a.model, "exp4_kv", res)
