"""Exp 7. Output-aware loop weights for calibration (our change to trajectory calibration).

GPTQ minimizes sum_t w_t E|dW x_t|^2. Trajectory calibration uses w_t = 1, i.e. every loop counts the same.
But the same local error does different damage at different loops, so weight each loop by that damage:

  bal     : w_t = 1 / tr(H_t)                     every loop counts the same (Exp 2)
  surv    : w_t = s_t^2 / tr(H_t)                 s_t = output error when only loop t runs at W4 (one number per loop)
  grad    : w_t,l = E |dL/dy_t,l|^2               y = output of layer l at loop t (one number per loop and layer)
  gradtok : w_t,l,i = |dL/dy_t,l,i|^2             the same, per token

--pick evaluates on held-out TRAINING windows only; the choice made there is then fixed for --test.
"""
import common
from common import log

a = common.args(methods="bal,surv,grad,gradtok", bits="4,3", calib=32, seq=512, budget=9.0, pick=0, test=0, lambada=1000, gradbs=2, tag="")

import os  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from loopquant import data, evals, quant  # noqa: E402
from loopquant.models import DATA, LoopModel  # noqa: E402

lm = LoopModel(a.model)
T, dev, BITS, METHODS = lm.T, lm.device, [int(b) for b in a.bits.split(",")], a.methods.split(",")
fp, mod = lm.variants["fp"], dict(lm.linears)
OUT = f"{DATA}/weights/{a.model}"
sites = lm.sites()
state, loop0 = {"t": 0, "j": 0}, lm.loop


def loop(h, ctx, t, kv=None):
    state["t"] = t
    return loop0(h, ctx, t, kv)


lm.loop = loop
cal = data.wikitext(lm, "train", a.seq, a.calib)
N, S, BS = len(cal), cal.shape[1], a.gradbs
batch = [cal[i:i + BS].to(dev) for i in range(0, N, BS)]
res = dict(model=a.model, T=T, sites=[s[0] for s in sites], eval={})
name = "exp7_weighted" + a.tag

# ---- |dL/dy|^2 for every (layer, loop, token): one backward pass through all loops per batch
g2 = {s[0]: torch.zeros(T, N, S, device=dev) for s in sites}
if any(m.startswith("grad") for m in METHODS):
    hooks = []

    def fwd(key):
        def f(m, x, y):
            t, j = state["t"], state["j"]

            def back(g):  # must return None, or it would replace the gradient
                g2[key][t, j * BS:j * BS + g.shape[0]].add_(g.float().pow(2).sum(-1))

            y.register_hook(back)
        return f

    for s in sites:
        hooks += [mod[n].register_forward_hook(fwd(s[0])) for n in s]
    for j, ids in enumerate(batch):
        state["j"] = j
        with torch.enable_grad():
            h, ctx = lm.begin(ids, j)
            h = h.detach().requires_grad_(True)
            for t in range(T):
                h = lm.loop(h, ctx, t)
            h = lm.readout(h, ctx)
            loss = sum(F.cross_entropy(lm.m.lm_head(x).float().flatten(0, 1), y.flatten(), reduction="sum") for x, y in zip(h[:, :-1].split(128, 1), ids[:, 1:].split(128, 1)))
            loss.backward()
        del h, loss
    for h in hooks:
        h.remove()
    res["grad_share"] = {k: (v.mean((1, 2)) / v.mean((1, 2)).sum()).tolist() for k, v in g2.items()}
    log("gradient energy per loop, median over layers", [round(x, 4) for x in torch.tensor(list(res["grad_share"].values())).median(0)[0].tolist()])

with torch.inference_mode():
    # ---- s_t: run one loop at W4, read the relative error at the output
    lm.add_variant("w4", {n: torch.cat([quant.rtn(x.to(dev), 4).bfloat16().cpu() for x in fp[n].split(512)]) for n in fp})
    surv = torch.zeros(T)
    for j, ids in enumerate(batch[:4]):
        ref = lm.rollout(ids, "fp", seed=j)[0].float()
        for t in range(T):
            surv[t] += float((lm.rollout(ids, ["w4" if u == t else "fp" for u in range(T)], seed=j)[0].float() - ref).norm() / ref.norm()) / 4
    lm.drop_variant("w4")
    lm.use("fp")
    res["surv"] = surv.tolist()
    log("surviving error per loop", [round(x, 3) for x in surv.tolist()])

    def run(which, fn):
        hs = [mod[s[0]].register_forward_pre_hook(lambda m, x, s=s: fn(s[0], state["t"], x[0].flatten(0, 1).float()) and None) for s in which]
        for j, ids in enumerate(batch):
            state["j"] = j
            lm.rollout(ids, "fp", seed=j)
        for h in hs:
            h.remove()

    tr = {s[0]: torch.zeros(T, device=dev) for s in sites}
    run(sites, lambda k, t, X: [tr[k][t].add_(X.pow(2).sum())])
    weight = {}
    for s in sites:
        k = s[0]
        b = torch.where(tr[k] > 0, tr[k].mean() / tr[k].clamp(min=1e-30), torch.zeros_like(tr[k]))  # an expert may get no token in some loop
        gl = g2[k].mean((1, 2))
        w = dict(bal=b, surv=b * surv.to(dev) ** 2 / (surv ** 2).mean().item(), grad=gl / gl.mean().clamp(min=1e-30))
        w["half"] = (w["bal"] * w["grad"]).sqrt()  # halfway between equal and gradient weights
        weight[k] = w
    res["weights"] = {m: {k: (v[m] * tr[k] / (v[m] * tr[k]).sum()).tolist() for k, v in weight.items()} for m in ("bal", "surv", "grad", "half")}

    Q = {(m, b): {} for m in METHODS for b in BITS}
    gib = lambda s: mod[s[0]].in_features ** 2 * 4 * len(METHODS) / 2**30
    chunks = [[]]
    for s in sites:
        if chunks[-1] and sum(map(gib, chunks[-1] + [s])) > a.budget:
            chunks.append([])
        chunks[-1].append(s)
    for ci, ch in enumerate(chunks):
        H = {(s[0], m): torch.zeros((mod[s[0]].in_features,) * 2, device=dev) for s in ch for m in METHODS}

        def acc(k, t, X):
            for m in METHODS:
                if m.startswith("gradtok"):
                    j = state["j"] * BS
                    u = g2[k][t, j:j + X.shape[0] // S].flatten() / g2[k].mean().clamp(min=1e-30)
                    if m == "gradtokc":  # clipped: no token counts more than 100 average ones
                        u = u.clamp(max=100)
                    H[k, m].addmm_((X * u[:, None]).T, X)
                else:
                    H[k, m].addmm_(X.T, X, alpha=float(weight[k][m][t]))

        run(ch, acc)
        for s in ch:
            w = torch.cat([fp[n] for n in s]).to(dev).float()
            for m in METHODS:
                Hi, dead, _ = quant.factor(H.pop((s[0], m)))
                for b in BITS:
                    for n, part in zip(s, quant.gptq(w, Hi, dead, b).split([fp[n].shape[0] for n in s])):
                        Q[m, b][n] = part.bfloat16().cpu()
                del Hi
        log(f"chunk {ci + 1}/{len(chunks)}")
    del g2
    torch.cuda.empty_cache()
    if a.test:
        for (m, b), q in Q.items():
            if m != "bal":
                torch.save(q, f"{OUT}/{m}_w{b}.pt")

    def evaluate(split, win, lam, ebs):
        base, ref = evals.ppl(lm, win, "fp", bs=ebs, keep=True)
        base["lambada"] = evals.lambada(lm, lam) if lam else []
        out = res["eval"][split] = dict(windows=len(win), fp=base)
        for b in BITS:
            for m in METHODS:
                lm.add_variant("q", Q[m, b])
                r = evals.ppl(lm, win, "q", bs=ebs, ref=ref)
                r["lambada"] = evals.lambada(lm, lam, "q") if lam else []
                r["dnll"] = evals.paired_ci(r["nll"], base["nll"])
                r["vs_bal"] = evals.paired_ci(r["nll"], out[f"bal_w{b}"]["nll"]) if m != "bal" else [0, 0, 0]
                out[f"{m}_w{b}"] = r
                log(f"{split} W{b} {m:8s} ppl {r['ppl']:.3f} dNLL {r['dnll'][0]:+.4f}  vs bal {r['vs_bal'][0]:+.4f} [{r['vs_bal'][1]:+.4f},{r['vs_bal'][2]:+.4f}] state_err {r['state_err']:.3f}" + (f" lambada {r['lambada'].mean():.3f}" if lam else ""))
                common.save(a.model, name, res)

    ebs = 4 if lm.family == "ouro" else 2  # as in Exp 2
    if a.pick:  # training windows that share no token position with the calibration windows
        pos = data.wikitext(lm, "train", a.seq, None).shape[0]
        b1, b2 = a.seq - (lm.bos is not None), 1024 - (lm.bos is not None)
        used = [(int(x) * b1, int(x) * b1 + b1) for x in torch.linspace(0, pos - 1, a.calib).long()]
        full = data.wikitext(lm, "train", 1024, None)
        free = [i for i in range(len(full)) if not any(i * b2 < e and s < i * b2 + b2 for s, e in used)]
        evaluate("train", full[free[len(free) // (2 * a.pick)::len(free) // a.pick][:a.pick]], None, ebs)
    if a.test:
        evaluate("test", data.wikitext(lm, "test", 1024, None if a.test < 0 else a.test), data.lambada(lm, a.lambada), ebs)
