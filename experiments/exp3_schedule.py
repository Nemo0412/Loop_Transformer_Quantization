"""Exp 3. Same weights every loop, but not the same precision every loop.

Storage is nested: a b-bit plane plus a 4-bit residual plane of the same matrix. A loop reads either
the first plane only ("lo") or both ("hi"). Unlike running W8 and BF16 side by side, nothing is stored twice.

Every schedule with the same number of hi loops reads the same number of weight bits, so differences
between them are due to placement only. Uniform W5/W6 are the honest iso-traffic baselines.
"""
import itertools
import random

import common
from common import log

a = common.args(windows=64, seq=1024, lo="rtn_w4", uniform="5,6,8")

import torch  # noqa: E402

from loopquant import data, evals, quant  # noqa: E402
from loopquant.models import DATA, LoopModel  # noqa: E402

lm = LoopModel(a.model)
T = lm.T
lobits = int(a.lo[-1])
win = data.wikitext(lm, "test", a.seq, a.windows)
bs = 4 if lm.family == "ouro" else 1 if a.model == "huginn3.5b" else 2
fp = {n: w.to("cpu", copy=True) for n, w in lm.variants["fp"].items()}
lo = torch.load(f"{DATA}/weights/{a.model}/{a.lo}.pt")
lm.add_variant("lo", lo)
lm.add_variant("hi", {n: quant.nested_high(fp[n].to(lm.device), lo[n].to(lm.device)).bfloat16().cpu() for n in fp})
res = dict(model=a.model, T=T, lo=a.lo, windows=len(win), rows=[])
base, ref = evals.ppl(lm, win, "fp", bs=bs, keep=True)
res["fp"] = base
log(f"BF16 ppl {base['ppl']:.3f}")


old = common.resume(a.model, f"exp3_schedule_{a.lo}")


def rec(kind, sched, bits, storage, hi=None):
    for r in old:
        if (r["kind"], r["hi"], r["read_bits"]) == (kind, hi, bits) and len(r["nll"]) == len(win):
            res["rows"].append(r)
            return common.save(a.model, f"exp3_schedule_{a.lo}", res)
    r = evals.ppl(lm, win, sched, bs=bs, ref=ref)
    d = evals.paired_ci(r["nll"], base["nll"])
    res["rows"].append(dict(kind=kind, hi=hi, read_bits=bits, stored_bits=storage, ppl=r["ppl"], acc=r["acc"],
                            state_err=r["state_err"], dnll=d, nll=r["nll"]))
    log(f"{kind:8s} hi={hi} read {bits:.2f} b/w  ppl {r['ppl']:.3f}  state_err {r['state_err']:.3f}  dNLL {d[0]:+.4f}")
    common.save(a.model, f"exp3_schedule_{a.lo}", res)


if T <= 6:
    sets = [("subset", s) for k in range(T + 1) for s in itertools.combinations(range(T), k)]
else:
    sets = [("late", ())] + [("late", tuple(range(T - k, T))) for k in (1, 2, 4, 8, 16, 32) if k <= T]
    sets += [("early", tuple(range(k))) for k in (1, 2, 4, 8, 16) if k <= T // 2]
    rng = random.Random(0)
    sets += [("random", tuple(sorted(rng.sample(range(T), T // 4)))) for _ in range(4)]
for kind, s in sets:
    rec(kind, ["hi" if t in s else "lo" for t in range(T)], lobits + 4 * len(s) / T, lobits + 4, [t + 1 for t in s])
lm.drop_variant("lo", "hi")
if a.lo.startswith("rtn"):
    for b in [int(x) for x in a.uniform.split(",")]:
        lm.add_variant("u", {n: torch.cat([quant.rtn(x.to(lm.device), b).bfloat16().cpu() for x in fp[n].split(512)]) for n in fp})
        rec("uniform", "u", b, b)
