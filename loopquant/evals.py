from __future__ import annotations

import math

import numpy as np
import torch


@torch.inference_mode()
def ppl(lm, windows, schedule="fp", T=None, kv=None, bs=4, ref=None, keep=False):
    """Perplexity with per-window sums. kv: factory returning a fresh hook per batch.

    ref: list of final FP states from a keep=True call, to report relative state error.
    """
    rows, states, e2, r2 = [], [], 0.0, 0.0
    for j, i in enumerate(range(0, len(windows), bs)):
        ids = windows[i:i + bs].to(lm.device)
        h, ctx = lm.rollout(ids, schedule, T=T, seed=j, kv=kv() if kv else None)
        if keep:
            states.append(h.cpu())
        if ref is not None:
            f = ref[j].to(lm.device).float()
            e2 += float((h.float() - f).pow(2).sum())
            r2 += float(f.pow(2).sum())
        rows += lm.nll(lm.readout(h, ctx), ids)
    a = np.array(rows)
    out = dict(ppl=math.exp(a[:, 0].sum() / a[:, 1].sum()), acc=a[:, 2].sum() / a[:, 1].sum(), nll=a[:, 0] / a[:, 1])
    if ref is not None:
        out["state_err"] = math.sqrt(e2 / r2)
    return (out, states) if keep else out


@torch.inference_mode()
def lambada(lm, items, schedule="fp", kv=None, bs=16):
    """Last-word accuracy: every target token must be the argmax. Right padding is safe (causal)."""
    order = sorted(range(len(items)), key=lambda i: len(items[i][0]))
    hit = np.zeros(len(items))
    for j, s in enumerate(range(0, len(order), bs)):
        idx = order[s:s + bs]
        n = max(len(items[i][0]) for i in idx)
        ids = torch.zeros(len(idx), n, dtype=torch.long)
        for r, i in enumerate(idx):
            ids[r, : len(items[i][0])] = torch.tensor(items[i][0])
        ids = ids.to(lm.device)
        h, ctx = lm.rollout(ids, schedule, seed=j, kv=kv() if kv else None)
        h = lm.readout(h, ctx)
        for r, i in enumerate(idx):
            seq, k = items[i]
            pred = lm.m.lm_head(h[r, len(seq) - k - 1:len(seq) - 1]).argmax(-1)
            hit[i] = float((pred == ids[r, len(seq) - k:len(seq)]).all())
    return hit


def paired_ci(a, b, n=5000, seed=0):
    """Bootstrap 95% CI of mean(a - b) over paired windows."""
    d = np.asarray(a) - np.asarray(b)
    idx = np.random.default_rng(seed).integers(0, len(d), (n, len(d)))
    return float(d.mean()), *[float(x) for x in np.percentile(d[idx].mean(1), [2.5, 97.5])]
