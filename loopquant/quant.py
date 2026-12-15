"""Weight quantizers: RTN, GPTQ with a loop-weighted Hessian, nested (4+4 bit) storage."""
from __future__ import annotations

import torch

GROUP = 128


def _scale_zero(block, bits):
    q = (1 << bits) - 1
    lo, hi = block.amin(1, keepdim=True).clamp(max=0), block.amax(1, keepdim=True).clamp(min=0)
    s = (hi - lo) / q
    s = torch.where(s > 0, s, torch.ones_like(s))
    return s, torch.round(-lo / s).clamp(0, q)


def _fake(x, s, z, bits):
    return (torch.round(x / s + z).clamp(0, (1 << bits) - 1) - z) * s


def rtn(w, bits, group=GROUP):
    w = w.float()
    out = torch.empty_like(w)
    for a in range(0, w.shape[1], group):
        b = w[:, a:a + group]
        out[:, a:a + group] = _fake(b, *_scale_zero(b, bits), bits)
    return out


def factor(H, damp=0.01):
    """Upper Cholesky factor of H^-1. Returns (factor, dead columns). H is consumed."""
    H = H.float()
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    mean = torch.diag(H).mean()
    eye = torch.arange(H.shape[0], device=H.device)
    for k in range(6):  # standard 1% damping, raised only if the factorization fails
        H[eye, eye] += damp * mean * (1 if k == 0 else 9 * 10 ** (k - 1))
        L, info = torch.linalg.cholesky_ex(H)
        if int(info):
            continue
        Hi, info = torch.linalg.cholesky_ex(torch.cholesky_inverse(L), upper=True)
        if not int(info):
            return Hi, dead, damp * 10 ** k
    raise RuntimeError("Hessian is not positive definite")


def gptq(w, Hi, dead, bits, group=GROUP):
    """GPTQ (Frantar et al. 2022), asymmetric, group size = block size."""
    W = w.float().clone()
    W[:, dead] = 0
    Q = torch.zeros_like(W)
    n = W.shape[1]
    for a in range(0, n, group):
        b = min(a + group, n)
        W1, U = W[:, a:b].clone(), Hi[a:b, a:b]
        s, z = _scale_zero(W1, bits)
        E = torch.zeros_like(W1)
        for i in range(b - a):
            q = _fake(W1[:, i:i + 1], s, z, bits)
            Q[:, a + i] = q[:, 0]
            e = (W1[:, i:i + 1] - q) / U[i, i]
            W1[:, i:] -= e * U[i:i + 1, i:]
            E[:, i] = e[:, 0]
        W[:, b:] -= E @ Hi[a:b, b:]
    if bool(dead.any()):
        Q[:, dead] = rtn(w, bits, group)[:, dead]
    return Q


def nested_high(w, low, bits=4):
    """High-precision view = stored low-bit codes + a quantized residual plane."""
    # Groups lie within a row, so working in row chunks gives the same result with far less scratch memory.
    f = lambda a, b: (b.float() + rtn(a.float() - b.float(), bits)).bfloat16()
    return torch.cat([f(w[i:i + 512], low[i:i + 512]) for i in range(0, w.shape[0], 512)])


def bits_per_weight(bits, group=GROUP, planes=1):
    """Codes plus a 16-bit scale and an 8-bit zero point per group and plane."""
    return bits + planes * 24 / group
