"""Exp 8. The same model with a different number of loops: is it the loop count that decides what works?

Weights are the ones calibrated at the default number of loops. Everything is compared with BF16 at the same T.
"""
import common
from common import log

a = common.args(loops="8,16,32,64", windows=32, bs=1)

import torch  # noqa: E402

from loopquant import data, evals, kv, quant  # noqa: E402
from loopquant.models import DATA, LoopModel  # noqa: E402

lm = LoopModel(a.model)
fp = lm.variants["fp"]
for n in ("rtn", "bal"):
    lm.add_variant(n, torch.load(f"{DATA}/weights/{a.model}/{n}_w4.pt"))
lm.add_variant("hi", {n: quant.nested_high(fp[n].to(lm.device), lm.variants["rtn"][n].to(lm.device)).cpu() for n in fp})
lm.add_variant("w5", {n: torch.cat([quant.rtn(x.to(lm.device), 5).bfloat16().cpu() for x in fp[n].split(512)]) for n in fp})
cal, win = data.wikitext(lm, "train", 512, 8), data.wikitext(lm, "test", 1024, a.windows)
rows = []
for T in map(int, a.loops.split(",")):
    lm.T, st = T, kv.StatsKV()
    with torch.inference_mode():
        for j in range(0, 8, 2):
            lm.rollout(cal[j:j + 2].to(lm.device), "fp", seed=j, kv=st)
    alpha, q = st.alpha(), max(1, T // 4)
    half = [4] + [2] * (T // 2 - 1) + [0] * (T - T // 2)
    cfg = [("W4 plain", "rtn", None), ("W4 calibrated", "bal", None), ("5 bits in every loop", "w5", None), ("8 bits in the last quarter", ["rtn"] * (T - q) + ["hi"] * q, None),
           ("8 bits in the first quarter", ["hi"] * q + ["rtn"] * (T - q), None), ("3-bit cache, each loop alone", "fp", lambda: kv.DirectKV([3] * T)),
           ("difference cache, 3 bits", "fp", lambda: kv.DeltaKV([4] + [3] * (T - 1), alpha)), ("difference cache, second half stores nothing", "fp", lambda: kv.DeltaKV(half, alpha))]
    base = evals.ppl(lm, win, "fp", bs=a.bs)
    log(f"T={T} BF16 ppl {base['ppl']:.3f}")
    rows.append(dict(T=T, config="BF16", ppl=base["ppl"], dnll=[0, 0, 0]))
    for nm, s, f in cfg:
        e = evals.ppl(lm, win, s, kv=f, bs=a.bs)
        rows.append(dict(T=T, config=nm, ppl=e["ppl"], dnll=evals.paired_ci(e["nll"], base["nll"])))
        log(f"T={T} {nm:46s} ppl {e['ppl']:.3f} dNLL {rows[-1]['dnll'][0]:+.4f}")
        common.save(a.model, "exp8_loops", dict(model=a.model, windows=len(win), rows=rows))
