"""Exp 5. Weights + schedule + cache together, and GSM8K generation for the Ouro models.

GSM8K: 8-shot chain of thought, greedy, same prompts as the earlier runs in this repo.
"""
import os
import common
from common import log

a = common.args(windows=64, seq=1024, lambada=1000, gsm=0, bs=4, only="", wmethod="bal", kvbits="", new=256)

import torch  # noqa: E402

from loopquant import data, evals, kv, quant  # noqa: E402
from loopquant.models import DATA, MODELS, LoopModel  # noqa: E402

lm = LoopModel(a.model)
bs, lbs = (1, 4) if MODELS[a.model].get("small_batch") else (2, 8)
T = lm.T
fp = {n: w.to("cpu", copy=True) for n, w in lm.variants["fp"].items()}
W = lambda n: torch.load(f"{DATA}/weights/{a.model}/{n}.pt")
st = kv.StatsKV()
cal = data.wikitext(lm, "train", 512, 8)
with torch.inference_mode():
    for j in range(0, 8, 4):
        lm.rollout(cal[j:j + 4].to(lm.device), "fp", seed=j, kv=st)
alpha = st.alpha()
late = max(1, T // 8) if T != 8 else 2
KB = [int(x) for x in a.kvbits.split(",")] if a.kvbits else ([4, 3, 3, 2] if T <= 6 else [4] + [3] * 15 + [0] * 16)
KB += [KB[-1]] * (T - len(KB))
hd = lm.m.config.head_dim
hi = ["lo"] * (T - late) + ["hi"] * late
delta = lambda: kv.DeltaKV(KB, alpha)
CFG = [  # name, weights, schedule, kv factory, kv bits
    ("BF16", None, "fp", None, 16.0),
    ("W4 RTN", "rtn_w4", "lo", None, 16.0),
    ("W4 loop-cal", a.wmethod + "_w4", "lo", None, 16.0),
    ("W4 loop-cal + late hi", a.wmethod + "_w4", hi, None, 16.0),
    ("W4 RTN + KV3 direct", "rtn_w4", "lo", lambda: kv.DirectKV([3] * T), kv.avg_bits([3] * T, hd)),
    # Exp 3: the late-hi schedule pays off at T=32 but loses to uniform W5 at T=4, so it is used only there.
    ("full", a.wmethod + "_w4", "lo" if T <= 6 else hi, delta, kv.avg_bits(KB, hd)),
    ("full, 4-bit cache", a.wmethod + "_w4", "lo" if T <= 6 else hi, lambda: kv.DeltaKV([4] * T, alpha), kv.avg_bits([4] * T, hd)),
]
for nm, bits in (("full, weighted bits", KB), ("full, weighted bits, 4-bit cache", [4] * T)):  # the plans of Exp 9, same budgets
    for r in common.load(a.model, "exp9_bits")["rows"] if (common.ROOT / "results" / a.model / "exp9_bits.json").exists() else []:
        if r["name"] == "weighted, 4 layer groups" and r["pattern"] == bits:
            plan = {(int(k[:-1]), k[-1]): v for k, v in r["plan"].items()}
            CFG.append((nm, a.wmethod + "_w4", CFG[5][2], lambda plan=plan: kv.PlanKV(plan, alpha), r["avg_bits"]))
pick = [int(i) for i in a.only.split(",")] if a.only else range(6)  # configs 6-8 only on request (--only)


class GenCache:
    """Growing K/V store. New tokens pass through the same per-loop codec as in Exp 4."""

    def __init__(self, codec):
        self.codec, self.s = codec or kv.KVHook(), {}

    loop = property(lambda self: self.codec.loop, lambda self, t: setattr(self.codec, "loop", t))

    def update(self, k, v, idx, *_, **__):
        k, v = self.codec.update(k, v, idx)
        key = (self.codec.loop, int(idx))
        if key not in self.s:  # first call is the prompt: reserve room for the answer once, so memory never grows
            self.s[key] = [x.new_empty(x.shape[0], x.shape[1], x.shape[2] + a.new, x.shape[3]) for x in (k, v)] + [0]
        buf = self.s[key]
        i, j = buf[2], buf[2] + k.shape[2]
        buf[0][:, :, i:j], buf[1][:, :, i:j], buf[2] = k, v, j
        return buf[0][:, :, :j], buf[1][:, :, :j]


@torch.inference_mode()
def generate(prompts, sched, codec):
    sched = [sched] * T if isinstance(sched, str) else sched
    enc = [([lm.bos] if lm.bos is not None else []) + lm.tok(p, add_special_tokens=False).input_ids for p in prompts]
    outer = GenCache(None)  # prelude and coda of the MoE model; the Ouro models have none
    n = max(map(len, enc))
    ids = torch.zeros(len(enc), n, dtype=torch.long, device=lm.device)
    att = torch.zeros(len(enc), n, dtype=torch.bool, device=lm.device)
    for i, e in enumerate(enc):
        ids[i, n - len(e):], att[i, n - len(e):] = torch.tensor(e, device=lm.device), True
    cache, out = GenCache(codec() if codec else None), [[] for _ in enc]
    done, txt = [False] * len(enc), [""] * len(enc)
    pos = (att.long().cumsum(1) - 1).clamp(min=0)
    eye = torch.eye(n, dtype=torch.bool, device=lm.device)
    mask = (torch.ones(n, n, dtype=torch.bool, device=lm.device).tril() & att[:, None, :] | eye)[:, None]
    cur = ids
    for _ in range(a.new):
        h, ctx = lm.begin(cur, position_ids=pos, mask=mask, cache=outer)
        for t in range(T):
            lm.use(sched[t])
            h = lm.loop(h, ctx, t, cache)
        nxt = lm.m.lm_head(lm.readout(h, ctx)[:, -1]).argmax(-1)
        for i, x in enumerate(nxt.tolist()):
            if not done[i]:
                out[i].append(x)
                txt[i] = lm.tok.decode(out[i])
                done[i] = "Question:" in txt[i] or x == lm.tok.eos_token_id
        if all(done):
            break
        att = torch.cat([att, torch.ones_like(att[:, :1])], 1)
        cur, pos, mask = nxt[:, None], pos[:, -1:] + 1, att[:, None, None, :]
    return txt


name = ("exp5_gsm8k_all" if a.gsm==1319 else "exp5_gsm8k") if a.gsm else "exp5_combined"
# Keep both planes on device during mixed-precision generation, avoiding per-token PCIe transfers.
if a.gsm and lm.offload and os.getenv("GSM_RESIDENT","1")=="1":
    lm.offload=False
    lm.variants["fp"]={n:m.weight.data for n,m in lm.linears}
res = dict(model=a.model, T=T, late=late, kv_bits=KB, wmethod=a.wmethod, rows=[])
if a.gsm:
    from gsm_prompt import build_prompt, extract_gold, extract_pred

    items = data.gsm8k(a.gsm)
else:
    win, lam = data.wikitext(lm, "test", a.seq, a.windows), data.lambada(lm, a.lambada)
loaded, base = None, None
old = {r["config"]: r for r in common.resume(a.model, name)}
for c in pick:
    nm, wf, sched, codec, kvb = CFG[c]
    if a.gsm and len(old.get(nm, {}).get("hits", [])) >= len(items):
        res["rows"].append(old[nm])
        continue
    if not a.gsm and len(old.get(nm, {}).get("nll", [])) == len(win) and old[nm]["kv_avg_bits"] == kvb:
        res["rows"].append(old[nm])
        base = base or old[nm]
        continue
    if wf and wf != loaded:
        lm.use("fp")
        lm.drop_variant("lo", "hi")
        lo = W(wf)
        lm.add_variant("lo", lo)
        lm.add_variant("hi", {n: quant.nested_high(fp[n].to(lm.device), lo[n].to(lm.device)).bfloat16().cpu() for n in fp})
        loaded = wf
    row = dict(config=nm, kv_avg_bits=kvb)
    if a.gsm:
        hit = old.get(nm, {}).get("hits", [])  # finished problems of an interrupted run
        for i in range(len(hit), len(items), a.bs):
            b = items[i:i + a.bs]
            for (q, g), t in zip(b, generate([build_prompt(q) for q, _ in b], sched, codec)):
                p = extract_pred(t)
                hit.append(float(p is not None and abs(float(p) - float(extract_gold(g))) < 1e-6))
            if i // a.bs % 10 == 9:
                log(nm, f"{len(hit)} problems, acc {sum(hit) / len(hit):.3f}")
                common.save(a.model, name, dict(res, rows=res["rows"] + [dict(row, gsm8k=sum(hit) / len(hit), hits=hit)]))
        row.update(gsm8k=sum(hit) / len(hit), hits=hit)
        log(f"{nm:24s} GSM8K {row['gsm8k']:.3f} (n={len(hit)})")
    else:
        r = evals.ppl(lm, win, sched, kv=codec, bs=bs)
        base = base or r
        l = evals.lambada(lm, lam, sched, kv=codec, bs=lbs)
        row.update(ppl=r["ppl"], dnll=evals.paired_ci(r["nll"], base["nll"]), lambada=l.mean(), lambada_hits=l, nll=r["nll"])
        log(f"{nm:24s} ppl {r['ppl']:.3f} dNLL {row['dnll'][0]:+.4f} lambada {l.mean():.3f} kv {kvb:.2f} b")
    res["rows"].append(row)
    common.save(a.model, name, res)
