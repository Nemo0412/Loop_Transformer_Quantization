"""Exp 6. Why does each part of the method work? Intermediate quantities and ablations.

  transfer : calibrate GPTQ on loop s only, measure the output error at loop t  (is the input distribution loop-specific?)
  traj     : state error and perplexity after every loop, for each configuration (where does each part remove error?)
  parts    : quantize one layer, or one kind of module, at a time                (where does calibration help?)
  cache    : K or V only, one loop only, alpha = 1, open-loop prediction          (which design choices of the delta cache matter?)
  drop     : the full method with one component removed
"""
import common
from common import log

a = common.args(parts="transfer,traj,parts,cache,drop", calib=32, seq=512, budget=9.0, cachewin=32, dropwin=64)

import torch  # noqa: E402

from loopquant import data, evals, kv, quant  # noqa: E402
from loopquant.models import DATA, MODELS, LoopModel  # noqa: E402

lm = LoopModel(a.model)
T, dev = lm.T, lm.device
small = MODELS[a.model].get("small_batch")
bs = 1 if small else 2  # same as Exp 4 and 5: the random initial state of the Raven models depends on the batch shape
W = lambda n: torch.load(f"{DATA}/weights/{a.model}/{n}.pt")
fp = lm.variants["fp"]
late = max(1, T // 8) if T != 8 else 2
KB = [4, 3, 3, 2] if T <= 6 else [4, 3, 3, 3, 2, 2, 2, 2] if T == 8 else [4] + [2] * (7 if a.model == "rllama1.4b" else 15) + [0] * (24 if a.model == "rllama1.4b" else 16)
todo = a.parts.split(",")


def put(part, obj):
    common.save(a.model, f"exp6_{part}", dict(model=a.model, T=T, **obj))


st = kv.StatsKV()
cal8 = data.wikitext(lm, "train", 512, 8)
with torch.inference_mode():
    for j in range(0, 8, 4):
        lm.rollout(cal8[j:j + 4].to(dev), "fp", seed=j, kv=st)
alpha = st.alpha()

# ------------------------------------------------------------------------------------------------ transfer
if "transfer" in todo:
    mod = dict(lm.linears)
    step = {"think14": 4, "think26": 8, "ouro1.4b": 4, "ouro2.6b": 8, "loopedmoe8.8b": 4}.get(a.model, 1)  # a subset of the layers  is enough here
    sites = [(gi, lm.kind(s[0]), s) for gi, (g, _) in enumerate(lm.groups) if gi % step == step // 2 for s in lm.sites(g)
             if ".experts." not in s[0]]  # an expert can get no token at all in a loop, so it has no samples to compare
    L = list(range(T)) if T <= 8 else [0, 1, 3, 7, 15, 31]
    cal = data.wikitext(lm, "train", a.seq, a.calib)
    val = data.wikitext(lm, "train", a.seq, a.calib * 2 + 1)[1::16][:4].to(dev)
    state, loop0 = {"t": 0}, lm.loop

    def loop(h, ctx, t, kv=None):
        state["t"] = t
        return loop0(h, ctx, t, kv)

    def run(ids, which, fn):
        hs = [mod[s[2][0]].register_forward_pre_hook(lambda m, x, s=s: fn(s[2][0], state["t"], x[0].reshape(-1, x[0].shape[-1]).float()) if state["t"] in L else None) for s in which]
        for j, i in enumerate(range(0, len(ids), 4)):
            lm.rollout(ids[i:i + 4].to(dev), "fp", seed=j)
        for h in hs:
            h.remove()

    lm.loop = loop
    gib = lambda s: mod[s[2][0]].in_features ** 2 * 4 * len(L) / 2**30
    chunks = [[]]
    for s in sites:
        if chunks[-1] and sum(map(gib, chunks[-1] + [s])) > a.budget:
            chunks.append([])
        chunks[-1].append(s)
    rows = []
    with torch.inference_mode():
        for ch in chunks:
            H = {(s[2][0], t): torch.zeros((mod[s[2][0]].in_features,) * 2, device=dev) for s in ch for t in L}

            def add(k, t, X):
                H[k, t].addmm_(X.T, X)

            run(cal, ch, add)
            D, F = {}, {}
            for s in ch:
                k = s[2][0]
                n = [H[k, t].norm() for t in L]
                cos = [[float((H[k, x] * H[k, y]).sum() / n[i] / n[j]) for j, y in enumerate(L)] for i, x in enumerate(L)]
                F[k] = torch.cat([fp[m] for m in s[2]]).to(dev).float()
                D[k, "rtn"] = (quant.rtn(F[k], 4) - F[k]).half()
                Hb = sum(H[k, t] / torch.diag(H[k, t]).sum() for t in L)
                for nm, h in [(t, H.pop((k, t))) for t in L] + [("bal", Hb)]:
                    Hi, dead, _ = quant.factor(h)
                    D[k, nm] = (quant.gptq(F[k], Hi, dead, 4) - F[k]).half()
                    del h, Hi
                rows.append(dict(layer=s[0], kind=s[1], name=k, cos=cos))
                del Hb
            num = {k: torch.zeros(T, device=dev) for k in D}
            den = {k: torch.zeros(T, device=dev) for k in F}

            def err(k, t, X):
                den[k][t] += (X @ F[k].T).pow(2).sum()
                for q in ["rtn", "bal"] + L:
                    num[k, q][t] += (X @ D[k, q].float().T).pow(2).sum()

            run(val, ch, err)
            for r in rows[-len(ch):]:
                k = r["name"]
                r["err"] = {str(q + 1 if isinstance(q, int) else q): (num[k, q] / den[k])[L].tolist() for q in ["rtn", "bal"] + L}
            put("transfer", dict(loops=[t + 1 for t in L], sites=rows))
            log("transfer", f"{len(rows)}/{len(sites)} sites")
            del D, F, H
            torch.cuda.empty_cache()
    lm.loop = loop0

if set(todo) - {"transfer"}:
    for n in ("rtn", "bal"):
        lm.add_variant(n, W(n + "_w4"))
    lm.add_variant("rtnhi", {n: quant.nested_high(fp[n].to(dev), lm.variants["rtn"][n].to(dev)).cpu() for n in fp})
    lm.add_variant("balhi", {n: quant.nested_high(fp[n].to(dev), lm.variants["bal"][n].to(dev)).cpu() for n in fp})
hi = lambda v, k=late: [v] * (T - k) + [v + "hi"] * k
direct3, delta = lambda: kv.DirectKV([3] * T), lambda: kv.DeltaKV(KB, alpha)

# ------------------------------------------------------------------------------------------------ traj
if "traj" in todo:
    win = data.wikitext(lm, "test", 512, 16)
    cfg = [("W4 plain", "rtn", None), ("W4 calibrated", "bal", None), ("W4 calibrated + late bits", hi("bal"), None),
           ("3-bit cache, each loop alone", "fp", direct3), ("difference cache", "fp", delta), ("W4 plain + 3-bit cache", "rtn", direct3),
           ("full method", "bal" if T <= 6 else hi("bal"), delta)]
    rows = [dict(config="BF16", ppl=torch.zeros(T), err=torch.zeros(T))] + [dict(config=c[0], ppl=torch.zeros(T), err=torch.zeros(T)) for c in cfg]
    nb = len(range(0, 16, 4))
    with torch.inference_mode():
        for j, i in enumerate(range(0, 16, 4)):
            ids, ref = win[i:i + 4].to(dev), []

            def rec(r, sched, codec):
                def on(t, h, ctx):
                    s = lm.nll(lm.readout(h, ctx), ids)
                    r["ppl"][t] += sum(v[0] for v in s) / sum(v[1] for v in s) / nb
                    if r["config"] == "BF16":
                        ref.append(h)
                    else:
                        r["err"][t] += float((h.float() - ref[t].float()).norm() / ref[t].float().norm()) / nb
                lm.rollout(ids, sched, seed=j, kv=codec() if codec else None, on_loop=on)

            rec(rows[0], "fp", None)
            for r, (_, s, c) in zip(rows[1:], cfg):
                rec(r, s, c)
    out = [dict(config=r["config"], ppl=r["ppl"].exp().tolist(), err=r["err"].tolist()) for r in rows]
    put("traj", dict(rows=out))
    for r in out:
        log("traj", f"{r['config']:32s} err {[round(x, 3) for x in (r['err'] if T <= 6 else r['err'][::6])]} ppl {r['ppl'][-1]:.2f}")

# ------------------------------------------------------------------------------------------------ parts
if "parts" in todo:
    win = data.wikitext(lm, "test", 512, 16)
    base, ref = evals.ppl(lm, win, "fp", bs=4, keep=True)
    kinds = {}
    for n in fp:
        kinds.setdefault(lm.kind(n), []).append(n)
    sel = [("layer", g, [n for n in fp if n == g or n.startswith(g + ".")]) for g, _ in lm.groups] + [("kind", k, v) for k, v in kinds.items()]
    rows = []
    for what, nm, names in sel:
        r = dict(what=what, name=nm, modules=len(names), params=sum(fp[n].numel() for n in names))
        for v in ("rtn", "bal"):
            lm.variants["part"] = {n: lm.variants[v if n in names else "fp"][n] for n in fp}
            lm.live = None
            e = evals.ppl(lm, win, "part", bs=4, ref=ref)
            r[v] = dict(dnll=evals.paired_ci(e["nll"], base["nll"]), state_err=e["state_err"])
        rows.append(r)
        put("parts", dict(rows=rows))
        log("parts", f"{what} {nm:14s} n={len(names):3d} rtn {r['rtn']['dnll'][0]:+.4f} bal {r['bal']['dnll'][0]:+.4f}")

# ------------------------------------------------------------------------------------------------ cache
class Only(kv.KVHook):
    """Apply a codec to K only, V only, or one loop only; everything else stays BF16."""

    def __init__(self, inner, which="kv", loops=None):
        super().__init__()
        self.inner, self.which, self.loops = inner, which, loops

    def code(self, x, layer, which):
        self.inner.loop = self.loop
        return self.inner.code(x, layer, which) if which in self.which and (self.loops is None or self.loop in self.loops) else x


class OpenDelta(kv.KVHook):
    """Open-loop prediction: the encoder subtracts the original previous loop, which the decoder does not have."""

    def __init__(self, bits, alpha):
        super().__init__()
        self.bits, self.alpha = bits, alpha

    def code(self, x, layer, which):
        b, t, x = self.bits[self.loop], self.loop, x.float()
        if t == 0:
            y = kv.q_last(x, b)
        else:
            al, (px, py) = self.alpha[layer, which, t], self.prev[layer, which]
            y = al * py + (kv.q_last(x - al * px, b) if b else 0)
        self.prev[layer, which] = (x, y)
        return y.to(torch.bfloat16)


if "cache" in todo:
    win = data.wikitext(lm, "test", 1024, a.cachewin)
    one = {k: 1.0 for k in alpha}
    B2 = [4] + [2] * (T - 1)
    cfg = []
    for b, nm in ((KB, "chosen"), (B2, "4,2,2,...")):
        cfg += [("design", nm, "closed loop, fitted alpha", lambda b=b: kv.DeltaKV(b, alpha)), ("design", nm, "closed loop, alpha = 1", lambda b=b: kv.DeltaKV(b, one)),
                ("design", nm, "open loop, fitted alpha", lambda b=b: OpenDelta(b, alpha))]
    cfg += [("design", "4,2,2,...", "each loop alone", lambda: kv.DirectKV(B2))]
    for w in "kv":
        cfg += [("which", w, "each loop alone, 3 bits", lambda w=w: Only(direct3(), w)), ("which", w, "differences", lambda w=w: Only(delta(), w))]
    for t in range(T) if T <= 8 else (0, 1, 3, 7, 15, 23, 31):
        cfg += [("loop", t + 1, "2 bits in this loop only", lambda t=t: Only(kv.DirectKV([2] * T), "kv", (t,)))]
    base, rows = evals.ppl(lm, win, "fp", bs=bs), []
    for what, nm, how, f in cfg:
        e = evals.ppl(lm, win, "fp", kv=f, bs=bs)
        rows.append(dict(what=what, name=nm, how=how, ppl=e["ppl"], dnll=evals.paired_ci(e["nll"], base["nll"])))
        put("cache", dict(windows=len(win), bits=KB, rows=rows))
        log("cache", what, nm, how, f"{rows[-1]['dnll'][0]:+.4f}")

# ------------------------------------------------------------------------------------------------ drop
if "drop" in todo:
    win = data.wikitext(lm, "test", 1024, a.dropwin)
    S = lambda v: v if T <= 6 else hi(v)
    cfg = [("full method", S("bal"), delta), ("without calibration", S("rtn"), delta), ("without differences (3 bits, each loop alone)", S("bal"), direct3), ("without cache quantization", S("bal"), None),
           ("without weight quantization", "fp", delta)]
    cfg += [("without late bits", "bal", delta)] if T > 6 else [("with late bits added", hi("bal"), delta)]
    base, rows = evals.ppl(lm, win, "fp", bs=bs), []
    for nm, s, f in cfg:
        e = evals.ppl(lm, win, s, kv=f, bs=bs)
        rows.append(dict(config=nm, ppl=e["ppl"], dnll=evals.paired_ci(e["nll"], base["nll"]), nll=e["nll"]))
        put("drop", dict(windows=len(win), fp=base, rows=rows))
        log("drop", f"{nm:46s} ppl {e['ppl']:.3f} dNLL {rows[-1]['dnll'][0]:+.4f}")
