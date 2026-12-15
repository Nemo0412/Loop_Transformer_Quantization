"""K/V cache quantizers. They plug in through the `update` hook both model families call.

The quantizer is the same everywhere: asymmetric min-max, one group per (token, head).
  direct : every loop's K and V is quantized on its own.
  delta  : closed-loop DPCM along the loop axis. Loop t stores Q(x_t - a_t * xhat_{t-1}),
           where a_t is one scalar per (layer, loop, K/V) fitted on calibration data.
           0 bits at a loop means nothing is stored and a_t * xhat_{t-1} is used.
"""
from __future__ import annotations

import math
from collections import defaultdict

import torch


def q_last(x, bits):
    x = x.float()
    lo, hi = x.amin(-1, keepdim=True), x.amax(-1, keepdim=True)
    s = (hi - lo) / ((1 << bits) - 1)
    s = torch.where(s > 0, s, torch.ones_like(s))
    return torch.round((x - lo) / s) * s + lo


class KVHook:
    """Base: identity. Subclasses transform each (K, V) as it is written."""

    def __init__(self):
        self.loop = 0
        self.prev = {}

    def update(self, k, v, idx, *_, **__):
        i = int(idx)
        return self.code(k, i, "k"), self.code(v, i, "v")

    def get_seq_length(self, *_):
        return 0

    def code(self, x, layer, which):
        return x


class DirectKV(KVHook):
    def __init__(self, bits):
        super().__init__()
        self.bits = bits  # list, one entry per loop

    def code(self, x, layer, which):
        return q_last(x, self.bits[self.loop]).type_as(x)


class ReuseKV(KVHook):
    """Loops after `keep` reuse loop `keep`'s cache. Stored planes use `bits`."""

    def __init__(self, keep, bits):
        super().__init__()
        self.keep, self.bits = keep, bits

    def code(self, x, layer, which):
        if self.loop >= self.keep:
            return self.prev[layer, which].type_as(x)
        y = q_last(x, self.bits)
        self.prev[layer, which] = y
        return y.type_as(x)


class DeltaKV(KVHook):
    def __init__(self, bits, alpha):
        super().__init__()
        self.bits, self.alpha = bits, alpha

    def code(self, x, layer, which):
        b, t = self.bits[self.loop], self.loop
        if t == 0:
            y = q_last(x, b)
        else:
            p = self.alpha[layer, which, t] * self.prev[layer, which]
            y = p if b == 0 else p + q_last(x.float() - p, b)
        self.prev[layer, which] = y
        return y.type_as(x)


class StatsKV(KVHook):
    """Least-squares cross-loop predictor and the residual energy it leaves."""

    def __init__(self):
        super().__init__()
        self.s = defaultdict(lambda: [0.0, 0.0, 0.0])

    def code(self, x, layer, which):
        y = x.float()
        if self.loop:
            p = self.prev[layer, which]
            s = self.s[layer, which, self.loop]
            s[0] += float((y * p).sum())
            s[1] += float((p * p).sum())
            s[2] += float((y * y).sum())
        self.prev[layer, which] = y
        return x

    def alpha(self):
        self.prev.clear()  # the last batch is no longer needed
        return {k: s[0] / max(s[1], 1e-12) for k, s in self.s.items()}

    def residual(self):
        """(energy of x_t - x_{t-1}, energy of x_t - a x_{t-1}), both relative to |x_t|^2."""
        return {k: ((s[2] - 2 * s[0] + s[1]) / s[2], 1 - s[0] ** 2 / (s[1] * s[2])) for k, s in self.s.items()}


class WeightedDelta(KVHook):
    """Our predictor: a weighted sum of the last `order` rebuilt loops, with separate weights for every head.

    x_t is predicted by sum_j w_j * xhat_{t-j}; only the difference is quantized, as in DeltaKV.
    The weights are fitted in closed loop: the loops are visited in order, and the regressors are the
    *rebuilt* caches at the chosen bits. Quantization noise is then part of the fit, so a noisy loop gets less weight.
    order=1, per="layer" is the one-scalar predictor of DeltaKV.
    """

    def __init__(self, bits, w=None, order=2, per="head"):
        super().__init__()
        self.bits, self.w, self.order, self.per = bits, {} if w is None else w, order, per
        self.fit = None  # loop being fitted; its normal equations accumulate in self.s
        self.s = {}

    def _x(self, key):
        past = self.prev[key]
        return torch.stack([past[min(j, len(past) - 1)] for j in range(self.order)], 0)  # order, batch, head, token, dim

    def code(self, x, layer, which):
        b, t, key = self.bits[self.loop], self.loop, (layer, which)
        if t == 0:
            self.prev.pop(key, None)
            y = q_last(x, b)
        else:
            X, z = self._x(key), x.float()
            if self.fit == t:
                A, c = torch.einsum("ibhnd,jbhnd->hij", X, X), torch.einsum("ibhnd,bhnd->hi", X, z)
                if self.per == "layer":
                    A, c = A.sum(0, keepdim=True), c.sum(0, keepdim=True)
                o = self.s.get(key, (0, 0))
                self.s[key] = (o[0] + A, o[1] + c)
                return x
            if self.fit is not None and t > self.fit:
                return x
            p = torch.einsum("hi,ibhnd->bhnd", self.w[layer, which, t].expand(X.shape[2], -1), X)
            y = p if b == 0 else p + q_last(z - p, b)
        self.prev[key] = ([y] + self.prev.get(key, []))[: self.order]
        return y.type_as(x)

    def solve(self):
        for (l, k), (A, c) in self.s.items():
            e = 1e-4 * A.diagonal(dim1=-2, dim2=-1).mean(-1)[:, None, None] * torch.eye(A.shape[-1], device=A.device)
            self.w[l, k, self.fit] = torch.linalg.solve((A + e).double(), c.double()[..., None])[..., 0].float()
        self.s = {}


def fit_weighted(lm, ids, bits, order=2, per="head", bs=2):
    """Fit the weights loop by loop on calibration tokens. Returns {(layer, K/V, loop): weights}."""
    m = WeightedDelta(bits, {}, order, per)
    with torch.inference_mode():
        for t in range(1, lm.T):
            m.fit = t
            for j in range(0, len(ids), bs):
                # The model itself runs on the original caches up to loop t, as for DeltaKV.
                lm.rollout(ids[j:j + bs].to(lm.device), "fp", T=t + 1, seed=j, kv=Teed(m))
            m.solve()
    m.prev.clear()
    return m.w


class Teed(KVHook):
    """Let a codec see the caches while the model keeps using the originals."""

    def __init__(self, inner):
        super().__init__()
        self.inner = inner

    def code(self, x, layer, which):
        self.inner.loop = self.loop
        self.inner.code(x, layer, which)
        return x


class PlanKV(KVHook):
    """DeltaKV with its own number of bits for every (layer, K/V, loop). plan[layer, "k"][loop] = bits."""

    def __init__(self, plan, alpha):
        super().__init__()
        self.plan, self.alpha = plan, alpha

    def code(self, x, layer, which):
        b, t = self.plan[layer, which][self.loop], self.loop
        p = self.alpha[layer, which, t] * self.prev[layer, which] if t else 0
        y = p if b == 0 else p + q_last(x.float() - p, b)
        self.prev[layer, which] = y
        return y.type_as(x)


def plan_bits(stats, budget, head_dim, choices=(0, 2, 3, 4, 5, 6), power=0.0):
    """Spend a cache budget where it removes the most error (our change to the difference cache).

    stats[layer, K/V] holds, per loop t: G = mean squared gradient of the loss with respect to the cache,
    R = energy the predictor leaves, A = alpha^2, N = elements; and kappa[t > 0][bits] = the share of the
    energy that a b-bit quantizer leaves. The error follows  E_t = kappa_b (R_t + A_t E_{t-1}),  and we minimize
        sum_t w_t E_t / S_t + lambda * bits,   S_t = energy of the cache
    over all bit sequences of a chain, then bisect lambda until the average number of bits meets the budget.
    The weight w_t is (G_t S_t)^power: power 0 counts all relative errors the same, power 1 is the first-order
    damage to the loss. With power=None it is measured: stats["W"] for rounding noise, stats["W0"] for a
    loop that stores nothing (a systematic error, which can do more damage than noise of the same size).
    """
    n = sum(len(s["G"]) for s in stats.values())
    weight = {k: s["W"] if power is None else [(g * e) ** power for g, e in zip(s["G"], s["S"])] for k, s in stats.items()}
    unit = sum(map(sum, weight.values())) / n  # keeps lambda in one range for every model

    def chain(s, w, lam):
        front = [(0.0, 0.0, ())]  # (cost so far, error energy of the last rebuilt loop, bits)
        for t in range(len(s["R"])):
            g, g0 = w[t] / unit / s["S"][t], (s["W0"][t] if power is None and "W0" in s else w[t]) / unit / s["S"][t]
            new = []
            for cost, e, bits in front:
                for b in choices if t else [c for c in choices if c]:
                    e2 = (s["kappa"][t > 0][b] if b else 1.0) * (s["R"][t] + s["A"][t] * e)
                    new.append((cost + (g if b else g0) * e2 + lam * (b + 24 / head_dim if b else 0), e2, bits + (b,)))
            new.sort()
            front, best = [], float("inf")
            for n in new:  # a sequence that costs more and leaves more error can never win
                if n[1] < best * 0.999:
                    front.append(n)
                    best = n[1]
            front = front[:200]
        return front[0][2]

    lo, hi = -40.0, 10.0  # log lambda
    for _ in range(40):
        mid = (lo + hi) / 2
        plan = {k: chain(s, weight[k], math.exp(mid)) for k, s in stats.items()}
        avg = sum(avg_bits(b, head_dim) for b in plan.values()) / len(plan)
        lo, hi = (mid, hi) if avg > budget else (lo, mid)
        if avg <= budget:
            good = plan, avg
        if 0 <= budget - avg < 0.005:
            break
    return good


def avg_bits(bits, head_dim):
    """Average stored bits per K/V element over the loops, with 24 bits of scale/offset per group."""
    return sum(b + 24 / head_dim if b else 0 for b in bits) / len(bits)
