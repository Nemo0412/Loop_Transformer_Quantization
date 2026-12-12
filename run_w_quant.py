#!/usr/bin/env python3
"""How to quantize the shared loop weights.

RTN is the baseline. GPTQ uses the same INT4 per-group grid, but the Hessian
of real loop activations decides the rounding and updates the remaining
weights. LoftQ then keeps a shared low-rank piece of W - W_q, initialized by
the activation-aware SVD, and fits that piece on calibration sequences.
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
    GROUP,
    load_ouro,
    load_tokens,
    make_ctx,
    one_loop,
    quantize_w4,
    restore,
    task_stats,
    write_csv,
)
from run_dw_checks import collect_grams, named_linears, roll, whiten_factors  # noqa: E402

BITS = 4
QMAX = (1 << BITS) - 1


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--loops", type=int, default=8)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--calib-seqs", type=int, default=16)
    p.add_argument("--eval-seqs", type=int, default=16)
    p.add_argument("--ranks", type=int, nargs="+", default=[16, 64])
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out", type=Path, default=ROOT / "predict_results")
    p.add_argument("--unit", action="store_true")
    p.add_argument("--smoke", action="store_true")
    return p.parse_args()


def group_scale_zero(block):
    w_min = block.amin(dim=1, keepdim=True)
    w_max = block.amax(dim=1, keepdim=True)
    scale = (w_max - w_min) / QMAX
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    zero = torch.round(-w_min / scale).clamp(0, QMAX)
    return scale, zero


def quant_columns(block, scale, zero):
    q = torch.round(block / scale + zero).clamp(0, QMAX)
    return (q - zero) * scale


def rtn(weight):
    out = torch.empty_like(weight)
    for start in range(0, weight.shape[1], GROUP):
        block = weight[:, start : start + GROUP]
        scale, zero = group_scale_zero(block)
        out[:, start : start + GROUP] = quant_columns(block, scale, zero)
    return out


def gptq(weight, hessian, damp=0.01):
    """INT4 asymmetric GPTQ. Group size and block size are both 128."""
    W = weight.float().clone()
    H = 0.5 * (hessian.float() + hessian.float().T)
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    damp_v = damp * torch.diag(H).mean()
    H.diagonal().add_(damp_v)
    try:
        chol = torch.linalg.cholesky(H)
    except RuntimeError:
        H.diagonal().add_(10 * damp_v)
        chol = torch.linalg.cholesky(H)
    Hinv = torch.cholesky_inverse(chol)
    Hinv = torch.linalg.cholesky(Hinv, upper=True)
    columns = W.shape[1]
    Q = torch.zeros_like(W)
    for i1 in range(0, columns, GROUP):
        i2 = min(i1 + GROUP, columns)
        count = i2 - i1
        W1 = W[:, i1:i2].clone()
        Q1 = torch.zeros_like(W1)
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]
        scale, zero = group_scale_zero(W[:, i1:i2])
        for i in range(count):
            w = W1[:, i]
            d = Hinv1[i, i].clamp(min=1e-8)
            q = quant_columns(w.unsqueeze(1), scale, zero).squeeze(1)
            Q1[:, i] = q
            err = (w - q) / d
            W1[:, i:] -= err.unsqueeze(1) * Hinv1[i, i:].unsqueeze(0)
            Err1[:, i] = err
        Q[:, i1:i2] = Q1
        W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]
    return Q


def unit_test():
    torch.manual_seed(0)
    out, inn, n = 32, 64, 400
    X = torch.randn(n, inn)
    W = torch.randn(out, inn)
    H = X.T @ X
    Qr = rtn(W)
    Qg = gptq(W, H)
    yr = (X @ (W - Qr).T).pow(2).mean()
    yg = (X @ (W - Qg).T).pow(2).mean()
    print(f"unit output mse RTN {float(yr):.5f} GPTQ {float(yg):.5f}", flush=True)
    if not (yg < yr):
        raise SystemExit("GPTQ did not beat RTN on the unit Hessian")


def apply_quant(linears, columns):
    rels = []
    for mod, q in zip(linears, columns):
        w = mod.weight.data.float()
        rels.append(float((q - w).norm() / w.norm().clamp(min=1e-8)))
        mod.weight.data.copy_(q.to(dtype=mod.weight.dtype))
    return sum(rels) / len(rels)


def ppl_rows(rows, arm):
    out = []
    for row in rows:
        out.append({
            "arm": arm,
            "loop": row["loop"],
            "ppl": row["ppl"],
            "token_acc": row["token_acc"],
        })
    return out


def lora_parameters(named, stash, grams, counts, rank):
    """Frozen activation-aware factors plus a zero residual that training may move."""
    params = []
    spec = []
    for (name, mod), w_fp in zip(named, stash):
        dW = (w_fp.float().to(mod.weight.device) - mod.weight.detach().float())
        fac = whiten_factors(dW, grams[name].to(dW.device), counts[name], rank, 1e-6)
        A0 = fac["V"].detach().float()
        B0 = (fac["U"] * fac["S"].unsqueeze(0)).detach().float()
        scale = (A0.norm() / B0.norm().clamp(min=1e-8)).sqrt()
        A0 = (A0 / scale).contiguous()
        B0 = (B0 * scale).contiguous()
        dA = torch.nn.Parameter(torch.zeros_like(A0))
        dB = torch.nn.Parameter(torch.zeros_like(B0))
        params.extend((dA, dB))
        spec.append((mod, A0, B0, dA, dB))
        del dW, fac
    return params, spec


def install_lora(spec):
    saved = []
    for mod, A0, B0, dA, dB in spec:
        orig = mod.forward

        def fwd(x, orig=orig, A0=A0, B0=B0, dA=dA, dB=dB):
            y = orig(x)
            z = torch.matmul(x.float(), A0 + dA)
            return (y.float() + torch.matmul(z, (B0 + dB).transpose(0, 1))).to(dtype=y.dtype)

        saved.append((mod, orig))
        mod.forward = fwd
    return saved


def restore_forward(saved):
    for mod, fwd in saved:
        mod.forward = fwd


def sequence_loss(model, ids_cpu, loops, device, which):
    ids = ids_cpu.unsqueeze(0).to(device)
    ctx = make_ctx(model, ids)

    def run_loop(h, mask, pos, position_ids, cache_position):
        local = {
            "embed": h,
            "mask": mask,
            "pos_emb": pos,
            "position_ids": position_ids,
            "cache_position": cache_position,
        }
        return one_loop(model, h, local)

    h = ctx["embed"]
    total = h.new_zeros((), dtype=torch.float32)
    n = 0
    for t in range(loops):
        h = torch.utils.checkpoint.checkpoint(
            run_loop, h, ctx["mask"], ctx["pos_emb"], ctx["position_ids"], ctx["cache_position"],
            use_reentrant=False,
        )
        if (t + 1) not in which:
            continue
        logits = model.lm_head(h[:, :-1, :]).float()
        total = total + F.cross_entropy(logits.reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1))
        n += 1
    return total / max(n, 1)


def fit_lora(model, spec, params, train, val, loops, device, epochs, lr):
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    which = {4, 8} if loops >= 8 else set(range(1, loops + 1))
    with torch.no_grad():
        rows, _ = roll(model, val, loops, device)
    best_val = rows[min(7, loops - 1)]["ppl"]
    best = [p.detach().clone() for p in params]
    print(f"  init val loop8 {best_val:.2f}", flush=True)
    stale = 0
    for epoch in range(epochs):
        total = 0.0
        for step, ids in enumerate(train):
            opt.zero_grad(set_to_none=True)
            loss = sequence_loss(model, ids, loops, device, which)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
            if epoch == 0 and step == 0:
                print(f"  first grad norm {float(grad_norm):.3f}", flush=True)
            opt.step()
            total += float(loss.detach())
        with torch.no_grad():
            rows, _ = roll(model, val, loops, device)
        val_ppl = rows[min(7, loops - 1)]["ppl"]
        print(f"  epoch {epoch:02d} train {total / len(train):.3f} val loop8 {val_ppl:.2f}", flush=True)
        if val_ppl < best_val - 1e-3:
            best_val = val_ppl
            best = [p.detach().clone() for p in params]
            stale = 0
        else:
            stale += 1
            if stale >= 3:
                print(f"  early stop at epoch {epoch}", flush=True)
                break
    with torch.no_grad():
        for p, saved in zip(params, best):
            p.copy_(saved)
    return best_val


def report(arm, rows):
    for loop in (4, 8):
        if loop > len(rows):
            continue
        row = rows[loop - 1]
        print(f"  {arm} loop {loop}: ppl {row['ppl']:.2f} acc {row['token_acc']:.3f}", flush=True)


def main():
    args = parse_args()
    if args.unit:
        unit_test()
        return
    if args.smoke:
        args.loops = 2
        args.seq_len = 64
        args.calib_seqs = 2
        args.eval_seqs = 1
        args.ranks = [4]
        args.epochs = 1
    torch.manual_seed(0)
    device = torch.device(args.device)
    T = args.loops

    print("loading Ouro-1.4B BF16", flush=True)
    model, tok = load_ouro(device, T)
    model.eval()
    named = named_linears(model)
    linears = [m for _, m in named]
    stash = [m.weight.data.detach().clone() for m in linears]
    tokens = load_tokens(tok, args.seq_len, args.calib_seqs + args.eval_seqs)
    calib = list(tokens[: args.calib_seqs])
    train = calib[: max(1, args.calib_seqs - max(1, args.calib_seqs // 4))]
    hold = calib[len(train):] or calib[:1]
    evals = list(tokens[args.calib_seqs:])

    print("BF16", flush=True)
    with torch.no_grad():
        bf, _ = roll(model, evals, T, device)
    report("BF16", bf)
    table = ppl_rows(bf, "BF16")

    print("RTN", flush=True)
    rel = quantize_w4(linears)
    print(f"  relative weight error {rel:.4f}", flush=True)
    with torch.no_grad():
        rtn_rows, _ = roll(model, evals, T, device)
    report("RTN", rtn_rows)
    table += ppl_rows(rtn_rows, "RTN")
    restore(linears, stash)

    print("GPTQ, one decoder layer at a time", flush=True)
    order = []
    for name, mod in named:
        key = name.split(".")[0]
        if not order or order[-1][0] != key:
            order.append((key, []))
        order[-1][1].append((name, mod))
    rels = []
    for key, members in order:
        print(f"  layer {key}", flush=True)
        with torch.no_grad():
            layer_grams, _ = collect_grams(model, members, calib, T, device)
        for name, mod in members:
            q = gptq(mod.weight.detach().float(), layer_grams[name])
            w = mod.weight.detach().float()
            rels.append(float((q - w).norm() / w.norm().clamp(min=1e-8)))
            mod.weight.data.copy_(q.to(dtype=mod.weight.dtype))
        del layer_grams
    print(f"  relative weight error {sum(rels) / len(rels):.4f}", flush=True)
    with torch.no_grad():
        g_rows, _ = roll(model, evals, T, device)
    report("GPTQ", g_rows)
    table += ppl_rows(g_rows, "GPTQ")
    write_csv(args.out / "w_quant.csv", table)
    if g_rows[min(7, T - 1)]["ppl"] > rtn_rows[min(7, T - 1)]["ppl"]:
        print("GPTQ loop-8 perplexity is higher, LoftQ stays on RTN", flush=True)
        restore(linears, stash)
        quantize_w4(linears)

    print("LoftQ Hessians on the quantized model", flush=True)
    with torch.no_grad():
        grams, counts = collect_grams(model, named, calib, T, device)
    for rank in args.ranks:
        print(f"LoftQ init rank {rank}", flush=True)
        params, spec = lora_parameters(named, stash, grams, counts, rank)
        saved = install_lora(spec)
        with torch.no_grad():
            init_rows, _ = roll(model, evals, T, device)
        report(f"LoftQ-init-{rank}", init_rows)
        table += ppl_rows(init_rows, f"LoftQ-init-{rank}")
        print(f"fit rank {rank}", flush=True)
        fit_lora(model, spec, params, train, hold, T, device, args.epochs, args.lr)
        with torch.no_grad():
            fit_rows, _ = roll(model, evals, T, device)
        report(f"LoftQ-{rank}", fit_rows)
        table += ppl_rows(fit_rows, f"LoftQ-{rank}")
        restore_forward(saved)
        del params, spec

    restore(linears, stash)
    write_csv(args.out / "w_quant.csv", table)
    print(f"wrote {args.out / 'w_quant.csv'}", flush=True)


if __name__ == "__main__":
    main()
