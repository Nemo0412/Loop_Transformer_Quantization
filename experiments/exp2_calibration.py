"""Exp 2. One weight matrix, T input distributions: which loops should calibrate GPTQ?

    H = sum_t w_t X_t^T X_t
  first : w = 1 at loop 1 only         (what a feed-forward GPTQ pipeline would do)
  last  : w = 1 at loop T only
  sum   : w = 1                        (trajectory calibration, arXiv 2609.30820)
  skip1 : sum without loop 1           (their per-checkpoint ablation)
  bal   : w_t = 1 / tr(X_t^T X_t)      (ours: every loop gets the same total weight, no knob)
"""
import common
from common import log

a = common.args(calib=32, seq=512, bits="4,3", eval_windows=0, eval_seq=1024, lambada=1000, stage="all")

import gc  # noqa: E402
import os  # noqa: E402

import torch  # noqa: E402

from loopquant import data, evals, quant  # noqa: E402
from loopquant.models import DATA, LoopModel  # noqa: E402

lm = LoopModel(a.model)
T, BITS = lm.T, [int(b) for b in a.bits.split(",")]
METHODS = ["rtn", "first", "last", "sum", "skip1", "bal"]
OUT = f"{DATA}/weights/{a.model}"
os.makedirs(OUT, exist_ok=True)
fp = {n: m.weight.data.detach().to("cpu", copy=True) for n, m in lm.linears}
mod = dict(lm.linears)

sites = [(x[0].split(".")[0], x) for x in lm.sites()]  # Linears that read the same tensor share one Hessian
key = lambda s: s[1][0]


def hooked(which, fn):
    """Run fn(site, loop, X) for the first Linear of each selected site."""
    hs = []
    for s in which:
        def pre(m, x, s=s):  # must return None, or the hook would replace the input
            fn(s, state["t"], x[0].reshape(-1, x[0].shape[-1]).float())

        hs.append(mod[key(s)].register_forward_pre_hook(pre))
    return hs


state = {"t": 0}
loop0 = lm.loop


def loop(h, ctx, t, kv=None):
    state["t"] = t
    return loop0(h, ctx, t, kv)


lm.loop = loop
cal = data.wikitext(lm, "train", a.seq, a.calib)
bs = 4
val = data.wikitext(lm, "train", a.seq, a.calib * 2 + 1)[1::16][:4].to(lm.device)  # disjoint windows


def run(ids_all, hooks):
    for j, i in enumerate(range(0, len(ids_all), bs)):
        lm.rollout(ids_all[i:i + bs].to(lm.device), "fp", seed=j)
    for h in hooks:
        h.remove()


res = dict(model=a.model, T=T, calib=a.calib, sites=[key(s) for s in sites])
Q = {(m, b): {} for m in METHODS for b in BITS}
with torch.inference_mode():
    tr = {key(s): torch.zeros(T, device=lm.device) for s in sites}
    run(cal, hooked(sites, lambda s, t, X: tr[key(s)][t].add_(X.pow(2).sum())))
    tr = {k: v.cpu() for k, v in tr.items()}
    res["trace_share"] = {k: (v / v.sum()).tolist() for k, v in tr.items()}
    log("loop-1 share of the summed Hessian trace: median",
        f"{float(torch.tensor([v[0] for v in res['trace_share'].values()]).median()):.3f}", "max",
        f"{max(v[0] for v in res['trace_share'].values()):.4f}")

    size = lambda s: mod[key(s)].in_features ** 2 * 4 / 2**30
    chunks, cur = [], []
    for s in sites:  # as many Hessians per pass as fit in ~2.6 GiB
        if cur and 2 * sum(map(size, cur + [s])) > 2.7:
            chunks.append(cur)
            cur = []
        cur.append(s)
    chunks.append(cur)
    res["errors"] = {f"{m}_w{b}": {} for m in METHODS for b in BITS}
    res["damp"] = {}
    for ci, ch in enumerate(chunks):
        H = {}
        for pair in (("first", "sum"), ("last", "bal")):
            A = {(key(s), k): torch.zeros((mod[key(s)].in_features,) * 2, device=lm.device) for s in ch for k in pair}

            def acc(s, t, X):
                k = key(s)
                for p in pair:
                    if p == "first" and t != 0 or p == "last" and t != T - 1:
                        continue
                    A[k, p].addmm_(X.T, X, alpha=float(tr[k].mean() / tr[k][t]) if p == "bal" else 1.0)

            run(cal, hooked(ch, acc))
            H.update({k: v.cpu() for k, v in A.items()})
            del A
            torch.cuda.empty_cache()
        if lm.offload:
            lm.m.to("cpu")
            torch.cuda.empty_cache()
        for s in ch:
            k = key(s)
            W = torch.cat([fp[n] for n in s[1]]).to(lm.device).float()
            cut = [fp[n].shape[0] for n in s[1]]
            for m in METHODS:
                fac = None
                if m != "rtn":
                    h = H[k, "sum"].to(lm.device) - H[k, "first"].to(lm.device) if m == "skip1" else H[k, m].to(lm.device)
                    fac = quant.factor(h)
                    res["damp"][f"{k}|{m}"] = fac[2]
                    del h
                for b in BITS:
                    q = quant.rtn(W, b) if m == "rtn" else quant.gptq(W, fac[0], fac[1], b)
                    for n, part in zip(s[1], q.split(cut)):
                        Q[m, b][n] = part.bfloat16().cpu()
                del fac
            del W
            torch.cuda.empty_cache()
        del H
        gc.collect()
        if lm.offload:
            lm.m.to(lm.device)
            lm.live = None
        # Relative output error each loop sees, on held-out FP activations.
        for m in METHODS:
            for b in BITS:
                dW = {key(s): torch.cat([Q[m, b][n].float() - fp[n].float() for n in s[1]]).to(lm.device) for s in ch}
                WW = {key(s): torch.cat([fp[n].float() for n in s[1]]).to(lm.device) for s in ch}
                num = {key(s): torch.zeros(T, device=lm.device) for s in ch}
                den = {key(s): torch.zeros(T, device=lm.device) for s in ch}

                def err(s, t, X):
                    k = key(s)
                    num[k][t] += (X @ dW[k].T).pow(2).sum()
                    den[k][t] += (X @ WW[k].T).pow(2).sum()

                run(val, hooked(ch, err))
                res["errors"][f"{m}_w{b}"].update({k: (num[k] / den[k]).tolist() for k in num})
                del dW, WW
        torch.cuda.empty_cache()
        log(f"chunk {ci + 1}/{len(chunks)} done, {sum(len(c) for c in chunks[:ci + 1])}/{len(sites)} sites")

    for m in METHODS:
        for b in BITS:
            if m in ("rtn", "sum", "bal"):
                torch.save(Q[m, b], f"{OUT}/{m}_w{b}.pt")
    common.save(a.model, "exp2_calibration", res)

    n = a.eval_windows or None
    win = data.wikitext(lm, "test", a.eval_seq, n)
    lam = data.lambada(lm, a.lambada)
    ebs = 4 if lm.family == "ouro" else 2
    res["eval_windows"], res["eval"] = len(win), {}
    r, ref = evals.ppl(lm, win, "fp", bs=ebs, keep=True)
    r["lambada"] = evals.lambada(lm, lam)
    res["eval"]["fp"] = r
    log(f"BF16 ppl {r['ppl']:.3f} lambada {r['lambada'].mean():.3f} on {len(win)} windows")
    for b in BITS:
        for m in METHODS:
            lm.add_variant("q", Q[m, b])
            r = evals.ppl(lm, win, "q", bs=ebs, ref=ref)
            r["lambada"] = evals.lambada(lm, lam, "q")
            d = evals.paired_ci(r["nll"], res["eval"]["fp"]["nll"])
            r["dnll_ci"] = d
            res["eval"][f"{m}_w{b}"] = r
            log(f"W{b} {m:6s} ppl {r['ppl']:.3f} state_err {r['state_err']:.3f} lambada {r['lambada'].mean():.3f} dNLL {d[0]:+.4f} [{d[1]:+.4f},{d[2]:+.4f}]")
            common.save(a.model, "exp2_calibration", res)
