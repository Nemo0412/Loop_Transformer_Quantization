#!/usr/bin/env python3
"""Experiments B and C: recursive error prediction without refitting on test data.

The scalar maps e_{t+1} = alpha_t e_t + b_t are fit once on calibration
sequences. Those coefficients stay fixed.

B. Recursive prediction. Set e_1 = 0, which is the only initial condition
available when the INT4 state is all we can see, and roll the fixed maps
forward to loops 2..8. No true error is read on the eval sequences.

C. Anchor ablation. Same coefficients and the same roll-out, but e_1 is the
real loop-1 error h_W4 - h_BF16. That anchor needs the BF16 state once.
Everything after loop 1 is still the recursion, not the true error.

A per-loop calibration mean is reported beside them. It is also a fixed
inference-time vector, and it is the right baseline for a prediction that
does not depend on the token.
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
    core_linears,
    fit_scalar,
    load_ouro,
    load_tokens,
    quantize_w4,
    rel_and_cos,
    restore,
    rms,
    roll,
    stack,
    task_stats,
    write_csv,
)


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


def recurse(steps, e1, loops):
    """steps[t] maps loop t+1 onto loop t+2. e1 is the loop-1 error."""
    out = [e1]
    e = e1
    for t in range(loops - 1):
        alpha, b = steps[t]
        e = alpha * e + b
        out.append(e)
    return out


def expand(pred, like):
    if pred.shape == like.shape:
        return pred
    if pred.dim() == 1:
        return pred.view(*([1] * (like.dim() - 1)), -1).expand_as(like)
    raise ValueError(f"cannot broadcast {tuple(pred.shape)} onto {tuple(like.shape)}")


def prediction_table(name, preds, h_q, h_bf, device):
    """preds[t] is either [D] or a list of per-sequence [1,S,D] tensors."""
    T = len(h_q[0])
    rows = []
    for t in range(T):
        err = torch.cat([(h_q[s][t] - h_bf[s][t]).reshape(-1, h_q[s][t].shape[-1])
                         for s in range(len(h_q))], 0)
        if isinstance(preds[t], list):
            hat = torch.cat([p.reshape(-1, p.shape[-1]) for p in preds[t]], 0)
        else:
            hat = expand(preds[t].cpu(), err)
        rel, cos = rel_and_cos(err, hat)
        rows.append({
            "arm": name,
            "loop": t + 1,
            "rel_rms": rel,
            "cosine": cos,
            "rms_err": rms(err),
            "rms_resid": rms(err - hat),
        })
    return rows


def compensate(model, seqs, h_q, h_bf, preds, device):
    T = len(h_q[0])
    dtype = next(model.parameters()).dtype
    acc = [dict(sq=0.0, n=0, ce=0.0, hit=0, ntok=0) for _ in range(T)]
    for s, ids_cpu in enumerate(seqs):
        ids = ids_cpu.unsqueeze(0).to(device)
        for t in range(T):
            hat = preds[t][s] if isinstance(preds[t], list) else preds[t]
            hat = expand(hat.to(device), h_q[s][t].to(device))
            h = (h_q[s][t].to(device) - hat).to(dtype)
            d = h.float() - h_bf[s][t].to(device)
            acc[t]["sq"] += float(d.pow(2).sum())
            acc[t]["n"] += d.numel()
            c, k, n = task_stats(model, h, ids)
            acc[t]["ce"] += c
            acc[t]["hit"] += k
            acc[t]["ntok"] += n
    rows = []
    for t, a in enumerate(acc):
        ce = a["ce"] / a["ntok"]
        rows.append({
            "loop": t + 1,
            "err_rms": math.sqrt(a["sq"] / a["n"]),
            "ppl": math.exp(ce) if ce < 40 else float("inf"),
            "token_acc": a["hit"] / a["ntok"],
        })
    return rows


def main():
    args = parse_args()
    if args.smoke:
        args.loops = 4
        args.seq_len = 64
        args.calib_seqs = 2
        args.eval_seqs = 2
    torch.manual_seed(0)
    torch.set_grad_enabled(False)
    device = torch.device(args.device)
    T = args.loops

    print("loading Ouro-1.4B BF16", flush=True)
    model, tok = load_ouro(device, T)
    linears = core_linears(model)
    stash = [m.weight.data.detach().clone() for m in linears]
    tokens = load_tokens(tok, args.seq_len, args.calib_seqs + args.eval_seqs)
    calib = list(tokens[: args.calib_seqs])
    evals = list(tokens[args.calib_seqs:])

    print("BF16 rollouts", flush=True)
    h_bf_c, _, _, _ = roll(model, calib, T, device)
    h_bf_e, ce_e, hit_e, ntok_e = roll(model, evals, T, device)
    bf = []
    for t in range(T):
        ce = ce_e[t] / ntok_e[t]
        bf.append({"ppl": math.exp(min(ce, 40)), "acc": hit_e[t] / ntok_e[t]})
        print(f"  BF16 eval loop {t+1}: ppl {bf[-1]['ppl']:.2f} acc {bf[-1]['acc']:.3f}", flush=True)

    print("W4A16 rollouts", flush=True)
    rel_w = quantize_w4(linears)
    print(f"  relative weight error {rel_w:.4f}", flush=True)
    h_q_c, _, _, _ = roll(model, calib, T, device)
    h_q_e, _, _, _ = roll(model, evals, T, device)

    e_c = [[h_q_c[s][t] - h_bf_c[s][t] for t in range(T)] for s in range(len(calib))]
    e_e = [[h_q_e[s][t] - h_bf_e[s][t] for t in range(T)] for s in range(len(evals))]
    steps = []
    mus = [stack(e_c, t).mean(0) for t in range(T)]
    for t in range(T - 1):
        steps.append(fit_scalar(stack(e_c, t).to(device), stack(e_c, t + 1).to(device)))
        # b lives with alpha; keep both on CPU for the token-independent roll
        alpha, b = steps[-1]
        steps[-1] = (alpha, b.detach().cpu())
        print(f"  alpha loop {t+1}->{t+2} = {alpha:.4f}  ||b|| = {float(b.norm()):.4f}", flush=True)

    D = mus[0].shape[0]
    zero = torch.zeros(D)
    # B: one shared trajectory, identical for every token
    pred_zero = recurse(steps, zero, T)
    # C: per-sequence anchor is the true loop-1 error; later steps do not see e_t
    pred_anchor = []
    for t in range(T):
        pred_anchor.append([])
    for s in range(len(evals)):
        rolled = recurse(steps, e_e[s][0], T)
        for t in range(T):
            pred_anchor[t].append(rolled[t])
    pred_mean = mus

    pred_rows = []
    pred_rows += prediction_table("B zero anchor", pred_zero, h_q_e, h_bf_e, device)
    pred_rows += prediction_table("C BF16 anchor", pred_anchor, h_q_e, h_bf_e, device)
    pred_rows += prediction_table("calib mean", pred_mean, h_q_e, h_bf_e, device)

    print("held-out recursive prediction", flush=True)
    for arm in ("B zero anchor", "C BF16 anchor", "calib mean"):
        bits = [f"{r['loop']}: rel {r['rel_rms']:.3f} cos {r['cosine']:.3f}"
                for r in pred_rows if r["arm"] == arm]
        print(f"  {arm}: {', '.join(bits)}", flush=True)

    comp_rows = []
    for name, preds in (
        ("B zero anchor", pred_zero),
        ("C BF16 anchor", pred_anchor),
        ("calib mean", pred_mean),
        ("W4 uncorrected", [zero for _ in range(T)]),
    ):
        print(f"compensate {name}", flush=True)
        rows = compensate(model, evals, h_q_e, h_bf_e, preds, device)
        for r in rows:
            r["arm"] = name
            r["ppl_bf16"] = bf[r["loop"] - 1]["ppl"]
            r["acc_bf16"] = bf[r["loop"] - 1]["acc"]
            comp_rows.append(r)
        last = rows[-1]
        mid = rows[min(3, T - 1)]
        print(f"  loop {mid['loop']}: err {mid['err_rms']:.4f} ppl {mid['ppl']:.2f} acc {mid['token_acc']:.3f}",
              flush=True)
        print(f"  loop {last['loop']}: err {last['err_rms']:.4f} ppl {last['ppl']:.2f} acc {last['token_acc']:.3f}",
              flush=True)

    restore(linears, stash)
    out = args.out
    write_csv(out / "recursive_prediction.csv", pred_rows)
    write_csv(out / "recursive_compensation.csv", comp_rows)
    coef_rows = [{"src_loop": t + 1, "dst_loop": t + 2, "alpha": steps[t][0],
                  "b_norm": float(steps[t][1].norm())} for t in range(T - 1)]
    write_csv(out / "recursive_coefficients.csv", coef_rows)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
