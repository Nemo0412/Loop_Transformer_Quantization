"""Exp 1. Which loop properties can a quantizer use?

(a) state convergence  : drift between consecutive loops, for h and for K/V
(b) error recursion    : all loops at W4, e_t split into propagated p_t and fresh q_t
(c) error forgetting   : quantize ONE loop only, follow that error to the last loop
"""
import common
from common import log

a = common.args(T=0, windows=8, seq=512)

import torch  # noqa: E402

from loopquant import data, evals, kv, quant  # noqa: E402
from loopquant.models import LoopModel  # noqa: E402

lm = LoopModel(a.model)
T = a.T or lm.T
win = data.wikitext(lm, "test", a.seq, a.windows)
lm.add_variant("w4", {n: quant.rtn(m.weight.data, 4).bfloat16().cpu() for n, m in lm.linears})
batches = [win[i:i + 4].to(lm.device) for i in range(0, len(win), 4)]
rel = lambda x, y: float((x - y).norm() / y.norm())
res = dict(model=a.model, T=T, loops=list(range(1, T + 1)))

with torch.inference_mode():
    drift, cos, nll = [torch.zeros(T) for _ in range(3)]
    e, p, q, gain = [torch.zeros(T) for _ in range(4)]
    stats = kv.StatsKV()
    ref = []
    for j, ids in enumerate(batches):
        hs = []
        _, ctx = lm.rollout(ids, "fp", T=T, seed=j, kv=stats, on_loop=lambda t, h, c: hs.append(h))
        h0, _ = lm.begin(ids, j)
        ref.append((h0, ctx, hs))
        for t in range(T):
            x, y = hs[t].float(), (hs[t - 1] if t else h0).float()
            drift[t] += rel(y, x) / len(batches)
            cos[t] += float(torch.cosine_similarity(x, y, dim=-1).mean()) / len(batches)
            r = lm.nll(lm.readout(hs[t], ctx), ids)
            nll[t] += sum(v[0] for v in r) / sum(v[1] for v in r) / len(batches)
        qs = []
        lm.rollout(ids, "w4", T=T, seed=j, on_loop=lambda t, h, c: qs.append(h))
        for t in range(T):  # exact split: e = p + q
            lm.use("w4")
            f = lm.loop(hs[t - 1] if t else h0, ctx, t).float()
            x = hs[t].float()
            n = x.norm()
            e[t] += float((qs[t].float() - x).norm() / n) / len(batches)
            q[t] += float((f - x).norm() / n) / len(batches)
            p[t] += float((qs[t].float() - f).norm() / n) / len(batches)
            if t:
                gain[t] += float((qs[t].float() - f).norm() / (qs[t - 1].float() - hs[t - 1].float()).norm()) / len(batches)
    res.update(drift=drift.tolist(), cos=cos.tolist(), ppl_at_loop=nll.exp().tolist(), e=e.tolist(), p=p.tolist(), q=q.tolist(), gain=gain.tolist())
    r = stats.residual()
    nl = len(lm.blocks)
    res["kv_delta"] = {w: [sum(r[l, w, t][0] for l in range(nl)) / nl for t in range(1, T)] for w in "kv"}
    res["kv_alpha_delta"] = {w: [sum(r[l, w, t][1] for l in range(nl)) / nl for t in range(1, T)] for w in "kv"}
    log("drift", [round(x, 3) for x in drift.tolist()])
    log("e", [round(x, 3) for x in e.tolist()])
    log("gain", [round(x, 2) for x in gain.tolist()])
    log("k residual (alpha)", [round(x, 3) for x in res["kv_alpha_delta"]["k"]])
    log("v residual (alpha)", [round(x, 3) for x in res["kv_alpha_delta"]["v"]])

    at = list(range(T)) if T <= 8 else sorted({0, 1, 2, 4, 8, 12, 16, 20, 24, 28, 30, 31} & set(range(T)))
    res["single"] = []
    base = sum(sum(v[0] for v in lm.nll(lm.readout(h[-1], c), ids)) for (h0, c, h), ids in zip(ref, batches))
    ntok = win.shape[0] * (win.shape[1] - 1)
    for i in at:
        curve, d = torch.zeros(T), 0.0
        for j, ids in enumerate(batches):
            h0, ctx, hs = ref[j]
            out = []
            h, _ = lm.rollout(ids, ["w4" if t == i else "fp" for t in range(T)], T=T, seed=j, on_loop=lambda t, h, c: out.append(h))
            for t in range(i, T):
                curve[t] += rel(out[t].float(), hs[t].float()) / len(batches)
            d += sum(v[0] for v in lm.nll(lm.readout(h, ctx), ids))
        res["single"].append(dict(loop=i + 1, curve=curve[i:].tolist(), dnll=(d - base) / ntok))
        log(f"W4 at loop {i + 1} only: error {curve[i]:.3f} -> {curve[-1]:.3f}, dNLL {(d - base) / ntok:+.4f}")
common.save(a.model, f"exp1_T{T}", res)
