#!/usr/bin/env python3
"""Deployable recursion: an MLP reads the quantized state and predicts alpha, b.

The embedding is shared, so the error entering loop 1 is zero. No BF16 anchor
is used. On every loop the fixed network sees only the W4 hidden state and
the loop index, and the running estimate obeys

    ehat_1 = b(h_1)
    ehat_{t+1} = alpha(h_{t+1}) * ehat_t + b(h_{t+1})

alpha and b are trained on calibration sequences and then frozen. Eval
sequences never contribute a true error, and the coefficients are not refit
there.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from run_cross_loop_predict import (  # noqa: E402
    core_linears,
    load_ouro,
    load_tokens,
    quantize_w4,
    restore,
    roll,
    task_stats,
    write_csv,
)
from run_recursive_predict import compensate, prediction_table  # noqa: E402


class ABMLP(nn.Module):
    def __init__(self, d, loops, hidden):
        super().__init__()
        self.loops = loops
        self.net = nn.Sequential(
            nn.LayerNorm(d + loops),
            nn.Linear(d + loops, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
        )
        self.alpha = nn.Linear(hidden, 1)
        self.bias = nn.Linear(hidden, d)
        nn.init.zeros_(self.alpha.weight)
        nn.init.zeros_(self.alpha.bias)
        nn.init.zeros_(self.bias.bias)

    def forward(self, h, loop_idx):
        mark = h.new_zeros(h.shape[0], self.loops)
        mark[:, loop_idx] = 1
        z = self.net(torch.cat([h, mark], dim=-1))
        alpha = 1.5 * torch.tanh(self.alpha(z).squeeze(-1))
        return alpha, self.bias(z)


def pack(h_q, h_bf, device):
    """List of per-loop [1,S,D] -> hq, err as [T,S,D] on device."""
    hq = torch.stack([h.squeeze(0) for h in h_q], 0).to(device)
    hb = torch.stack([h.squeeze(0) for h in h_bf], 0).to(device)
    return hq, hq - hb


def recur(mlp, hq):
    """hq [T,S,D]. Returns list of [S,D] predictions. Carries ehat, not the truth."""
    ehat = hq.new_zeros(hq.shape[1], hq.shape[2])
    preds = []
    for t in range(hq.shape[0]):
        alpha, b = mlp(hq[t], t)
        ehat = alpha.unsqueeze(-1) * ehat + b
        preds.append(ehat)
    return preds


def regression_loss(preds, err):
    loss = preds[0].new_zeros(())
    for t, pred in enumerate(preds):
        loss = loss + (pred - err[t]).pow(2).mean()
    return loss / len(preds)


def score_split(mlp, packs):
    """Mean residual ratio and cosine, averaged over sequences then loops 2..T."""
    rels, cosines = [], []
    per_loop = None
    mlp.eval()
    with torch.no_grad():
        for hq, err in packs:
            preds = recur(mlp, hq)
            if per_loop is None:
                per_loop = [[] for _ in preds]
            for t, pred in enumerate(preds):
                resid = pred - err[t]
                rel = torch.sqrt(resid.pow(2).mean() / err[t].pow(2).mean().clamp(min=1e-12))
                an = err[t].norm(dim=-1).clamp(min=1e-8)
                bn = pred.norm(dim=-1).clamp(min=1e-8)
                cos = ((err[t] * pred).sum(-1) / (an * bn)).mean()
                per_loop[t].append((float(rel), float(cos)))
                if t > 0:
                    rels.append(float(rel))
                    cosines.append(float(cos))
    summary = [(
        sum(v[0] for v in per_loop[t]) / len(per_loop[t]),
        sum(v[1] for v in per_loop[t]) / len(per_loop[t]),
    ) for t in range(len(per_loop))]
    return sum(rels) / len(rels), sum(cosines) / len(cosines), summary


def predict_cpu(mlp, h_q):
    """Per-sequence recursion. Returns preds[t][s] as CPU [1,S,D]."""
    T = len(h_q[0])
    preds = [[] for _ in range(T)]
    mlp.eval()
    with torch.no_grad():
        for s in range(len(h_q)):
            hq = torch.stack([h.squeeze(0) for h in h_q[s]], 0).to(next(mlp.parameters()).device)
            rolled = recur(mlp, hq)
            for t, pred in enumerate(rolled):
                preds[t].append(pred.detach().float().cpu().unsqueeze(0))
    return preds


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--loops", type=int, default=8)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--train-seqs", type=int, default=12)
    p.add_argument("--val-seqs", type=int, default=4)
    p.add_argument("--eval-seqs", type=int, default=16)
    p.add_argument("--hidden", type=int, default=512)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out", type=Path, default=ROOT / "predict_results")
    p.add_argument("--smoke", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    if args.smoke:
        args.loops = 4
        args.seq_len = 64
        args.train_seqs = 2
        args.val_seqs = 1
        args.eval_seqs = 1
        args.hidden = 32
        args.epochs = 3
    torch.manual_seed(0)
    device = torch.device(args.device)
    T = args.loops
    n_calib = args.train_seqs + args.val_seqs

    print("loading Ouro-1.4B BF16", flush=True)
    model, tok = load_ouro(device, T)
    linears = core_linears(model)
    stash = [m.weight.data.detach().clone() for m in linears]
    tokens = load_tokens(tok, args.seq_len, n_calib + args.eval_seqs)
    train_ids = list(tokens[: args.train_seqs])
    val_ids = list(tokens[args.train_seqs: n_calib])
    eval_ids = list(tokens[n_calib:])

    print("BF16 and W4A16 rollouts", flush=True)
    h_bf_tr, _, _, _ = roll(model, train_ids, T, device)
    h_bf_va, _, _, _ = roll(model, val_ids, T, device)
    h_bf_ev, ce_e, hit_e, ntok_e = roll(model, eval_ids, T, device)
    rel_w = quantize_w4(linears)
    print(f"  relative weight error {rel_w:.4f}", flush=True)
    h_q_tr, _, _, _ = roll(model, train_ids, T, device)
    h_q_va, _, _, _ = roll(model, val_ids, T, device)
    h_q_ev, _, _, _ = roll(model, eval_ids, T, device)
    bf = []
    for t in range(T):
        ce = ce_e[t] / ntok_e[t]
        bf.append({"ppl": math.exp(min(ce, 40)), "acc": hit_e[t] / ntok_e[t]})

    train_packs = [pack(h_q_tr[s], h_bf_tr[s], device) for s in range(len(train_ids))]
    val_packs = [pack(h_q_va[s], h_bf_va[s], device) for s in range(len(val_ids))]
    d = train_packs[0][0].shape[-1]
    mlp = ABMLP(d, T, args.hidden).to(device)
    opt = torch.optim.AdamW(mlp.parameters(), lr=args.lr, weight_decay=1e-2)
    n_param = sum(p.numel() for p in mlp.parameters())
    print(f"MLP hidden {args.hidden} params {n_param/1e6:.2f}M", flush=True)

    best_state = None
    best_val = float("inf")
    stale = 0
    for epoch in range(args.epochs):
        mlp.train()
        opt.zero_grad()
        total = 0.0
        for hq, err in train_packs:
            loss = regression_loss(recur(mlp, hq), err)
            (loss / len(train_packs)).backward()
            total += float(loss.detach())
        torch.nn.utils.clip_grad_norm_(mlp.parameters(), 1.0)
        opt.step()
        tr_rel, tr_cos, _ = score_split(mlp, train_packs)
        va_rel, va_cos, _ = score_split(mlp, val_packs)
        print(f"  epoch {epoch:02d} train rel {tr_rel:.3f} cos {tr_cos:.3f}  "
              f"val rel {va_rel:.3f} cos {va_cos:.3f}", flush=True)
        if va_rel < best_val - 1e-4:
            best_val = va_rel
            best_state = {k: v.detach().cpu().clone() for k, v in mlp.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= 15:
                print(f"  early stop at epoch {epoch}", flush=True)
                break
    mlp.load_state_dict(best_state)
    mlp.to(device)

    _, _, val_loops = score_split(mlp, val_packs)
    print("val per loop:", " ".join(
        f"{t+1}:{rel:.3f}/{cos:.3f}" for t, (rel, cos) in enumerate(val_loops)
    ), flush=True)

    preds = predict_cpu(mlp, h_q_ev)
    pred_rows = prediction_table("MLP alpha,b", preds, h_q_ev, h_bf_ev, device)
    zero = [torch.zeros(d) for _ in range(T)]
    comp_rows = []
    for name, hat in (("MLP alpha,b", preds), ("W4 uncorrected", zero)):
        rows = compensate(model, eval_ids, h_q_ev, h_bf_ev, hat, device)
        for r in rows:
            r["arm"] = name
            r["ppl_bf16"] = bf[r["loop"] - 1]["ppl"]
            r["acc_bf16"] = bf[r["loop"] - 1]["acc"]
            comp_rows.append(r)
        last = rows[-1]
        print(f"{name} loop {T}: err {last['err_rms']:.4f} ppl {last['ppl']:.2f} "
              f"acc {last['token_acc']:.3f}", flush=True)
    for r in pred_rows:
        print(f"  loop {r['loop']}: rel {r['rel_rms']:.3f} cos {r['cosine']:.3f}", flush=True)

    restore(linears, stash)
    out = args.out
    write_csv(out / "mlp_prediction.csv", pred_rows)
    write_csv(out / "mlp_compensation.csv", comp_rows)
    torch.save({"state": best_state, "hidden": args.hidden, "loops": T, "d": d}, out / "mlp_ab.pt")
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
