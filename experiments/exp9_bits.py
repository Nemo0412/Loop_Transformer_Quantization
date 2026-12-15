"""Exp 9. Our change to the difference cache: bits set by a weighted error.

The hand-made patterns give every layer, and K and V, the same bits. Here kv.plan_bits picks the bits of every
(layer, loop, K/V) so that the total weighted relative error is smallest for the same budget. The weights:
  "automatic"          all relative errors count the same
  "automatic, power p" how much the loss gradient reacts to them, to the power p (--powers)
  "weighted"           measured: disturb one loop's K or V in one group of layers, and see how far the output moves.
                       Rounding noise (3 bits) and a loop that stores nothing are measured separately.

  --pick N : N held-out TRAINING windows     --test N : the test windows of Exp 4
"""
import common
from common import log

a = common.args(pick=0, test=0, lambada=500, tag="", powers="0,m4", gradseq=16)

import math  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from loopquant import data, evals, kv  # noqa: E402
from loopquant.models import MODELS, LoopModel  # noqa: E402

lm = LoopModel(a.model)
T, hd, dev = lm.T, lm.m.config.head_dim, lm.device
bs, lbs = (1, 4) if MODELS[a.model].get("small_batch") else (2, 8)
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
    W[n], W0[n] = measure(groups, False), measure(groups, True)
    for nm, (g, w), v in [("rounding", *x) for x in W[n].items()] + [("stale", *x) for x in W0[n].items()]:
        log(f"measured weight, {nm}, layer group {g + 1}/{n}, {w}", [float(f"{x:.2g}") for x in v[:: max(1, T // 8)] + v[-1:]])
for nm, D in (("measured", W), ("measured_stale", W0)):
    res[nm] = {str(n): {f"{g}{w}": v for (g, w), v in x.items()} for n, x in D.items()}

if a.pick:  # training windows that share no token position with the calibration windows
    full, k = data.wikitext(lm, "train", 1024, None), data.wikitext(lm, "train", 512, None).shape[0]
    b1, b2 = 512 - (lm.bos is not None), 1024 - (lm.bos is not None)
    cs = [int(x) * b1 for n in (a.gradseq, 8) for x in torch.linspace(0, k - 1, n).long()]
    free = [i for i in range(len(full)) if not any(i * b2 < c + b1 and c < i * b2 + b2 for c in cs)]
    win, lam = full[free[len(free) // (2 * a.pick)::len(free) // a.pick][: a.pick]], None
else:
    win, lam = data.wikitext(lm, "test", 1024, a.test), data.lambada(lm, a.lambada)
base = evals.ppl(lm, win, "fp", bs=bs)
base["lambada"] = evals.lambada(lm, lam, bs=lbs) if lam else []
res.update(windows=len(win), fp=base)
log(f"BF16 ppl {base['ppl']:.3f}")
if T <= 6:
    hand = [[4, 4, 4, 4], [4, 3, 3, 3], [4, 3, 3, 2], [4, 3, 2, 2], [4, 2, 2, 2]]
else:
    hand = [[4] + [2] * (k - 1) + [0] * (T - k) for k in ((4, 8, 12, 16) if T >= 32 else (3, 4, 6, 8))] + ([[4, 3, 3, 3, 2, 2, 2, 2], [4] + [3] * 7] if T == 8 else [])
for bits in hand:
    B = kv.avg_bits(bits, hd)
    ref = None
    for nm in ["hand-made"] + a.powers.split(","):
        if nm == "hand-made":
            plan, avg = {k: bits for k in stats}, B
        else:
            n = int(nm[1:]) if nm[0] == "m" else 0
            if n:
                for (l, w), x in stats.items():
                    g = next(g for g in range(n) if l < L * (g + 1) // n)
                    x["W"], x["W0"] = W[n][g, w], W0[n][g, w]
            plan, avg = kv.plan_bits(stats, B, hd, CH, power=None if n else float(nm))
            nm = ("weighted" if n == 1 else f"weighted, {n} layer groups") if n else f"automatic, power {nm}" if float(nm) else "automatic"
        f = lambda: kv.PlanKV(plan, alpha)
        r = evals.ppl(lm, win, "fp", kv=f, bs=bs)
        ref = ref or r
        row = dict(name=nm, pattern=bits, budget=B, avg_bits=avg, ppl=r["ppl"], nll=r["nll"], dnll=evals.paired_ci(r["nll"], base["nll"]), vs_hand=evals.paired_ci(r["nll"], ref["nll"]),
                   mean_bits={w: [sum(plan[l, w][t] for l in range(L)) / L for t in range(T)] for w in "kv"}, plan={f"{l}{w}": list(plan[l, w]) for l, w in plan})
        if lam:
            row["lambada"] = evals.lambada(lm, lam, kv=f, bs=lbs).mean()
        res["rows"].append(row)
        common.save(a.model, "exp9_bits" + a.tag, res)
        log(f"{B:.2f} b {nm:24s} used {avg:.2f}  dNLL {row['dnll'][0]:+.4f}  vs hand {row['vs_hand'][0]:+.4f} [{row['vs_hand'][1]:+.4f},{row['vs_hand'][2]:+.4f}]" + (f" lambada {row['lambada']:.3f}" if lam else "")
            + f"  K {[round(x, 1) for x in row['mean_bits']['k'][:16]]} V {[round(x, 1) for x in row['mean_bits']['v'][:16]]}")
