#!/usr/bin/env python3
"""Is the weight-quantization error low-rank under real activations?

For every core linear, Delta W = W - W_q is factored by SVD. Rank-k keeps the
leading factors. On a W4A16 forward, the recovered fraction of the output
error is

    R_k = 1 - E ||X (Delta W - Delta W_k)||^2 / E ||X Delta W||^2

The basis comes only from Delta W. Activations are the inputs the quantized
layer actually sees. When R_k is computed, the same sequences also produce
the uncorrected perplexity. Separate forwards add X Delta W_k back onto each
linear output and record loop perplexity.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from run_cross_loop_predict import (  # noqa: E402
    CORE,
    core_linears,
    load_ouro,
    load_tokens,
    one_loop,
    make_ctx,
    quantize_w4,
    restore,
    task_stats,
    write_csv,
)

KS = (8, 16, 32, 64, 128, 256)
PPL_KS = (8, 16, 64, 256)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--loops", type=int, default=8)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--eval-seqs", type=int, default=16)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out", type=Path, default=ROOT / "predict_results")
    p.add_argument("--smoke", action="store_true")
    return p.parse_args()


def layer_kind(name):
    return name.split(".")[-1]


def factor_delta(named, stash, device, rank):
    """Exact SVD of Delta W = W - W_q. Keeps the leading `rank` factors."""
    factors = {}
    fro = []
    for (name, mod), w_fp in zip(named, stash):
        dW = (w_fp.float() - mod.weight.detach().float()).to(device)
        mod._dW = dW
        U, S, Vh = torch.linalg.svd(dW, full_matrices=False)
        k = min(rank, S.shape[0])
        energy = S.pow(2)
        total = energy.sum().clamp(min=1e-12)
        csum = torch.cumsum(energy, 0) / total
        factors[name] = {
            "V": Vh[:k].T.contiguous(),
            "S": S[:k].contiguous(),
            "U": U[:, :k].contiguous(),
            "kind": layer_kind(name),
        }
        fro.append({
            "name": name,
            "kind": layer_kind(name),
            "shape": f"{tuple(dW.shape)}",
            **{f"fro_{r}": float(csum[r - 1]) for r in KS if r <= k},
        })
        del U, S, Vh, dW
    return factors, fro


def correction_forward(orig, V, S, U):
    def fwd(x):
        y = orig(x)
        z = torch.matmul(x, V) * S
        return y + torch.matmul(z, U.transpose(0, 1))
    return fwd


def install_correction(named, factors, k, dtype):
    saved = []
    for name, mod in named:
        fac = factors[name]
        V = fac["V"][:, :k].to(dtype)
        S = fac["S"][:k].to(dtype)
        U = fac["U"][:, :k].to(dtype)
        saved.append((mod, mod.forward))
        mod.forward = correction_forward(mod.forward, V, S, U)
    return saved


def restore_forward(saved):
    for mod, fwd in saved:
        mod.forward = fwd


def measure_and_eval(model, named, factors, seqs, T, device, ranks):
    """W4 forward. Accumulates activation-weighted R_k and task stats."""
    buckets = {}

    def slot(kind, loop):
        key = (kind, loop)
        if key not in buckets:
            buckets[key] = {
                "full": 0.0,
                "part": torch.zeros(len(ranks), device=device),
                "tokens": 0,
            }
        return buckets[key]

    loop_i = [0]
    handles = []

    def make_hook(name):
        fac = factors[name]
        V = fac["V"]
        S = fac["S"]
        kind = fac["kind"]

        def hook(mod, args, output):
            x = args[0].detach().float().reshape(-1, args[0].shape[-1])
            full = float((x @ mod._dW.T).pow(2).sum())
            proj = (x @ V) * S
            col = proj.pow(2).sum(0)
            taken = []
            running = 0.0
            cursor = 0
            for r in ranks:
                running += float(col[cursor:r].sum())
                taken.append(running)
                cursor = r
            part = torch.tensor(taken, device=device)
            n = x.shape[0]
            for kind_key in (kind, "all"):
                for loop_key in (loop_i[0], -1):
                    acc = slot(kind_key, loop_key)
                    acc["full"] += full
                    acc["part"] += part
                    acc["tokens"] += n
        return hook

    for name, mod in named:
        mod._fp_weight = mod._fp_weight
        handles.append(mod.register_forward_hook(make_hook(name)))

    ce = [0.0] * T
    hit = [0] * T
    ntok = [0] * T
    for ids_cpu in seqs:
        ids = ids_cpu.unsqueeze(0).to(device)
        ctx = make_ctx(model, ids)
        h = ctx["embed"]
        for t in range(T):
            loop_i[0] = t
            h = one_loop(model, h, ctx)
            c, k, n = task_stats(model, h, ids)
            ce[t] += c
            hit[t] += k
            ntok[t] += n
    for hnd in handles:
        hnd.remove()

    rows = []
    for (kind, loop), acc in sorted(buckets.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        for i, r in enumerate(ranks):
            rows.append({
                "kind": kind,
                "loop": "all" if loop < 0 else loop + 1,
                "k": r,
                "R": float(acc["part"][i] / max(acc["full"], 1e-12)),
                "energy": acc["full"],
                "tokens": acc["tokens"] // max(len(named), 1) if kind == "all" else acc["tokens"],
            })
    ppl = []
    for t in range(T):
        loss = ce[t] / ntok[t]
        ppl.append({
            "k": 0,
            "loop": t + 1,
            "ppl": math.exp(min(loss, 40)),
            "token_acc": hit[t] / ntok[t],
        })
    return rows, ppl


def eval_ppl(model, seqs, T, device):
    ce = [0.0] * T
    hit = [0] * T
    ntok = [0] * T
    for ids_cpu in seqs:
        ids = ids_cpu.unsqueeze(0).to(device)
        ctx = make_ctx(model, ids)
        h = ctx["embed"]
        for t in range(T):
            h = one_loop(model, h, ctx)
            c, k, n = task_stats(model, h, ids)
            ce[t] += c
            hit[t] += k
            ntok[t] += n
    rows = []
    for t in range(T):
        loss = ce[t] / ntok[t]
        rows.append({
            "loop": t + 1,
            "ppl": math.exp(min(loss, 40)),
            "token_acc": hit[t] / ntok[t],
        })
    return rows


def main():
    args = parse_args()
    ranks = list(KS)
    ppl_ks = list(PPL_KS)
    if args.smoke:
        args.loops = 2
        args.seq_len = 64
        args.eval_seqs = 1
        ranks = [8, 16]
        ppl_ks = [8]
    torch.manual_seed(0)
    torch.set_grad_enabled(False)
    device = torch.device(args.device)
    T = args.loops

    print("loading Ouro-1.4B BF16", flush=True)
    model, tok = load_ouro(device, T)
    named = [(n, m) for n, m in model.model.layers.named_modules()
             if isinstance(m, torch.nn.Linear) and layer_kind(n) in CORE]
    linears = [m for _, m in named]
    assert len(linears) == len(core_linears(model))
    stash = [m.weight.data.detach().clone() for m in linears]
    for mod, w in zip(linears, stash):
        mod._fp_weight = w
    tokens = load_tokens(tok, args.seq_len, 16 + args.eval_seqs)
    evals = list(tokens[16: 16 + args.eval_seqs])

    print("BF16 perplexity", flush=True)
    bf = eval_ppl(model, evals, T, device)
    for row in bf:
        row["k"] = -1
        print(f"  BF16 loop {row['loop']}: ppl {row['ppl']:.2f} acc {row['token_acc']:.3f}", flush=True)

    rel = quantize_w4(linears)
    print(f"W4 relative weight error {rel:.4f}", flush=True)
    print("SVD of Delta W", flush=True)
    factors, fro_rows = factor_delta(named, stash, device, max(ranks))
    for kind in CORE:
        rows = [r for r in fro_rows if r["kind"] == kind]
        bits = []
        for r in ranks:
            key = f"fro_{r}"
            bits.append(f"{r}:{sum(row[key] for row in rows) / len(rows):.3f}")
        print(f"  frobenius {kind}: {' '.join(bits)}", flush=True)

    print("activation-weighted R_k on the W4 forward", flush=True)
    rk_rows, w4_rows = measure_and_eval(model, named, factors, evals, T, device, ranks)
    for row in rk_rows:
        if row["kind"] == "all" and row["loop"] == "all":
            print(f"  all loops k={row['k']}: R={row['R']:.3f}", flush=True)
    for row in w4_rows:
        print(f"  W4 loop {row['loop']}: ppl {row['ppl']:.2f} acc {row['token_acc']:.3f}", flush=True)

    ppl_rows = [dict(r, arm="BF16") for r in bf] + [dict(r, arm="W4") for r in w4_rows]
    dtype = next(model.parameters()).dtype
    for k in ppl_ks:
        print(f"correct rank-{k}", flush=True)
        saved = install_correction(named, factors, k, dtype)
        rows = eval_ppl(model, evals, T, device)
        restore_forward(saved)
        for row in rows:
            row["k"] = k
            row["arm"] = f"rank-{k}"
            ppl_rows.append(row)
        last = rows[-1]
        print(f"  loop {last['loop']}: ppl {last['ppl']:.2f} acc {last['token_acc']:.3f}", flush=True)

    restore(linears, stash)
    out = args.out
    write_csv(out / "lowrank_dw_Rk.csv", rk_rows)
    write_csv(out / "lowrank_dw_frobenius.csv", fro_rows)
    write_csv(out / "lowrank_dw_ppl.csv", ppl_rows)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
