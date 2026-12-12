#!/usr/bin/env python3
"""Two checks on the weight residual Delta W = W - W_q.

1. Exact recovery. Add the full X @ Delta W inside every core linear.
   If the hook is right, the loop hidden state and WikiText perplexity
   return to the BF16 run.

2. Activation-aware SVD. Factor Delta W in the norm ||X Delta W||, using
   the Gram matrix of real W4 inputs from calibration sequences. Held-out
   sequences then measure R_k and the corrected perplexity. The weight SVD
   is measured on the same pass.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from run_cross_loop_predict import (  # noqa: E402
    CORE,
    load_ouro,
    load_tokens,
    make_ctx,
    one_loop,
    quantize_w4,
    restore,
    task_stats,
    write_csv,
)
from run_lowrank_dw import install_correction, layer_kind, restore_forward  # noqa: E402

RANKS = (8, 16, 32, 64, 128, 256)
PPL_KS = (8, 16, 64, 256)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--loops", type=int, default=8)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--calib-seqs", type=int, default=16)
    p.add_argument("--eval-seqs", type=int, default=16)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out", type=Path, default=ROOT / "predict_results")
    p.add_argument("--smoke", action="store_true")
    return p.parse_args()


def named_linears(model):
    return [(n, m) for n, m in model.model.layers.named_modules()
            if isinstance(m, torch.nn.Linear) and layer_kind(n) in CORE]


def attach_delta(named, stash, device):
    for (name, mod), w_fp in zip(named, stash):
        mod._fp_weight = w_fp
        mod._dW = (w_fp.float() - mod.weight.detach().float()).to(device)
        mod._name = name


def exact_forward(orig, dW):
    def fwd(x):
        y = orig(x)
        delta = torch.matmul(x.float(), dW.transpose(0, 1))
        return (y.float() + delta).to(dtype=y.dtype)
    return fwd


def install_exact(named):
    saved = []
    for _, mod in named:
        saved.append((mod, mod.forward))
        mod.forward = exact_forward(mod.forward, mod._dW)
    return saved


def check_one_linear(mod, dtype):
    x = torch.randn(2, 8, mod.in_features, device=mod.weight.device, dtype=dtype)
    y_fp = F.linear(x, mod._fp_weight, mod.bias)
    y = mod(x)
    err = (y.float() - y_fp.float()).abs()
    base = y_fp.float().abs().mean().clamp(min=1e-8)
    return float(err.max()), float(err.mean() / base)


def roll(model, seqs, T, device, reference=None):
    """PPL, and if reference hidden states are given, the relative RMS to them."""
    ce = [0.0] * T
    hit = [0] * T
    ntok = [0] * T
    sq = [0.0] * T
    ref_sq = [0.0] * T
    n = [0] * T
    stored = [] if reference is None else None
    for s, ids_cpu in enumerate(seqs):
        ids = ids_cpu.unsqueeze(0).to(device)
        ctx = make_ctx(model, ids)
        h = ctx["embed"]
        loops = []
        for t in range(T):
            h = one_loop(model, h, ctx)
            c, k, ntok_t = task_stats(model, h, ids)
            ce[t] += c
            hit[t] += k
            ntok[t] += ntok_t
            if reference is None:
                loops.append(h.detach().float().cpu())
            else:
                d = h.float() - reference[s][t].to(device)
                sq[t] += float(d.pow(2).sum())
                ref_sq[t] += float(reference[s][t].float().pow(2).sum())
                n[t] += d.numel()
        if reference is None:
            stored.append(loops)
    rows = []
    for t in range(T):
        loss = ce[t] / ntok[t]
        row = {
            "loop": t + 1,
            "ppl": math.exp(min(loss, 40)),
            "token_acc": hit[t] / ntok[t],
        }
        if reference is not None:
            row["rel_rms"] = math.sqrt(sq[t] / max(ref_sq[t], 1e-12))
        rows.append(row)
    return rows, stored


def collect_grams(model, named, seqs, T, device):
    grams = {name: torch.zeros(mod.in_features, mod.in_features, device=device)
             for name, mod in named}
    counts = {name: 0 for name, _ in named}

    def make_hook(name):
        def hook(mod, args, output):
            x = args[0].detach().float().reshape(-1, args[0].shape[-1])
            grams[name].addmm_(x.T, x)
            counts[name] += x.shape[0]
        return hook

    handles = [mod.register_forward_hook(make_hook(name)) for name, mod in named]
    roll(model, seqs, T, device)
    for hnd in handles:
        hnd.remove()
    return grams, counts


def whiten_factors(dW, gram, count, rank, floor):
    """Rank-k factor of dW that is optimal for this Gram matrix."""
    G = gram / max(count, 1)
    G = 0.5 * (G + G.T)
    evals, evecs = torch.linalg.eigh(G)
    lam_max = float(evals[-1].clamp(min=1e-12))
    lam = evals.clamp(min=floor * lam_max)
    g_inv_sqrt = (evecs * lam.rsqrt().unsqueeze(0)) @ evecs.T
    white = dW @ (evecs * lam.sqrt().unsqueeze(0)) @ evecs.T
    U, S, Vh = torch.linalg.svd(white, full_matrices=False)
    k = min(rank, S.shape[0])
    V = Vh[:k].T.contiguous()
    raw = evals.clamp(min=0)
    return {
        "U": U[:, :k].contiguous(),
        "S": S[:k].contiguous(),
        "V": (g_inv_sqrt @ V).contiguous(),
        "gram_top16": float(raw[-16:].sum() / raw.sum().clamp(min=1e-12)),
        "gram_top64": float(raw[-64:].sum() / raw.sum().clamp(min=1e-12)),
    }


def weight_factors(dW, rank):
    U, S, Vh = torch.linalg.svd(dW, full_matrices=False)
    k = min(rank, S.shape[0])
    return {
        "U": U[:, :k].contiguous(),
        "S": S[:k].contiguous(),
        "V": Vh[:k].T.contiguous(),
    }


def measure_rk(model, named, aware, weight, seqs, T, device, ranks):
    buckets = {}

    def slot(method, kind):
        key = (method, kind)
        if key not in buckets:
            buckets[key] = {
                "full": 0.0,
                "resid": torch.zeros(len(ranks), device=device),
            }
        return buckets[key]

    def make_hook(name, kind):
        dW = named_mod[name]._dW
        aw = aware[name]
        wt = weight[name]

        def one(x, fac, k):
            z = torch.matmul(x, fac["V"][:, :k]) * fac["S"][:k]
            return torch.matmul(z, fac["U"][:, :k].T)

        def hook(mod, args, output):
            x = args[0].detach().float().reshape(-1, args[0].shape[-1])
            full = torch.matmul(x, dW.T)
            full_e = float(full.pow(2).sum())
            for method, fac in (("aware", aw), ("weight", wt)):
                resid = []
                for k in ranks:
                    resid.append(float((full - one(x, fac, k)).pow(2).sum()))
                for key in (kind, "all"):
                    acc = slot(method, key)
                    acc["full"] += full_e
                    acc["resid"] += torch.tensor(resid, device=device)
        return hook

    named_mod = {name: mod for name, mod in named}
    handles = [mod.register_forward_hook(make_hook(name, layer_kind(name)))
               for name, mod in named]
    roll(model, seqs, T, device)
    for hnd in handles:
        hnd.remove()
    rows = []
    for (method, kind), acc in sorted(buckets.items()):
        for i, k in enumerate(ranks):
            rows.append({
                "method": method,
                "kind": kind,
                "k": k,
                "R": float(1.0 - acc["resid"][i] / max(acc["full"], 1e-12)),
            })
    return rows


def main():
    args = parse_args()
    ranks = list(RANKS)
    ppl_ks = list(PPL_KS)
    if args.smoke:
        args.loops = 2
        args.seq_len = 64
        args.calib_seqs = 1
        args.eval_seqs = 1
        ranks = [8, 16]
        ppl_ks = [16]
    torch.manual_seed(0)
    torch.set_grad_enabled(False)
    device = torch.device(args.device)
    T = args.loops
    dtype = None

    print("loading Ouro-1.4B BF16", flush=True)
    model, tok = load_ouro(device, T)
    dtype = next(model.parameters()).dtype
    named = named_linears(model)
    linears = [m for _, m in named]
    stash = [m.weight.data.detach().clone() for m in linears]
    tokens = load_tokens(tok, args.seq_len, args.calib_seqs + args.eval_seqs)
    calib = list(tokens[: args.calib_seqs])
    evals = list(tokens[args.calib_seqs:])

    print("BF16 reference", flush=True)
    bf_rows, bf_h = roll(model, evals, T, device)
    for row in bf_rows:
        print(f"  loop {row['loop']}: ppl {row['ppl']:.2f} acc {row['token_acc']:.3f}", flush=True)

    rel_w = quantize_w4(linears)
    attach_delta(named, stash, device)
    print(f"W4 relative weight error {rel_w:.4f}", flush=True)

    saved = install_exact(named)
    layer_max, layer_rel = check_one_linear(named[0][1], dtype)
    print(f"single linear exact check max {layer_max:.3e} rel mean {layer_rel:.3e}", flush=True)
    print("full-rank Delta W recovery", flush=True)
    exact_rows, _ = roll(model, evals, T, device, reference=bf_h)
    restore_forward(saved)
    for row, bf in zip(exact_rows, bf_rows):
        row["ppl_bf16"] = bf["ppl"]
        row["acc_bf16"] = bf["token_acc"]
        print(f"  loop {row['loop']}: ppl {row['ppl']:.2f} acc {row['token_acc']:.3f} "
              f"rel {row['rel_rms']:.4e}", flush=True)

    print("calibration Grams", flush=True)
    grams, counts = collect_grams(model, named, calib, T, device)
    print("activation-aware and weight factors", flush=True)
    aware = {}
    weight = {}
    gram_rows = []
    for name, mod in named:
        aware[name] = whiten_factors(mod._dW, grams[name], counts[name], max(ranks), 1e-6)
        weight[name] = weight_factors(mod._dW, max(ranks))
        gram_rows.append({
            "name": name,
            "kind": layer_kind(name),
            "gram_top16": aware[name]["gram_top16"],
            "gram_top64": aware[name]["gram_top64"],
        })
        del grams[name]
    for kind in list(CORE) + ["all"]:
        rows = gram_rows if kind == "all" else [r for r in gram_rows if r["kind"] == kind]
        t16 = sum(r["gram_top16"] for r in rows) / len(rows)
        t64 = sum(r["gram_top64"] for r in rows) / len(rows)
        print(f"  gram energy {kind}: top16 {t16:.3f} top64 {t64:.3f}", flush=True)

    print("held-out R_k", flush=True)
    rk_rows = measure_rk(model, named, aware, weight, evals, T, device, ranks)
    for row in rk_rows:
        if row["kind"] == "all":
            print(f"  {row['method']} k={row['k']}: R={row['R']:.3f}", flush=True)

    ppl_rows = []
    for row in bf_rows:
        ppl_rows.append({**row, "arm": "BF16"})
    print("W4 uncorrected", flush=True)
    w4_rows, _ = roll(model, evals, T, device, reference=bf_h)
    for row in w4_rows:
        ppl_rows.append({**row, "arm": "W4"})
        print(f"  loop {row['loop']}: ppl {row['ppl']:.2f} rel {row['rel_rms']:.3f}", flush=True)
    for k in ppl_ks:
        print(f"aware rank-{k}", flush=True)
        saved = install_correction(named, aware, k, dtype)
        rows, _ = roll(model, evals, T, device, reference=bf_h)
        restore_forward(saved)
        for row in rows:
            ppl_rows.append({**row, "arm": f"aware-{k}"})
        last = rows[-1]
        print(f"  loop {last['loop']}: ppl {last['ppl']:.2f} acc {last['token_acc']:.3f} "
              f"rel {last['rel_rms']:.3f}", flush=True)

    restore(linears, stash)
    out = args.out
    write_csv(out / "dw_exact.csv", exact_rows)
    write_csv(out / "dw_aware_Rk.csv", rk_rows)
    write_csv(out / "dw_aware_ppl.csv", ppl_rows)
    write_csv(out / "dw_aware_gram.csv", gram_rows)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
