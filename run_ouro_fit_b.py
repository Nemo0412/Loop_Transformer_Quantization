#!/usr/bin/env python3
"""Fit the per-loop injection on calibration text and subtract it.

After each quantized loop the state that was just produced predicts the
fresh injection

    q = F(h_in; Wq) - F(h_in; W)
    q ≈ (h_q @ V) @ U^T + c

and that prediction is removed before the next loop. U, V, c are fit on a
WikiText slice that is disjoint from the error-eval slice. The same maps are
applied inside the model forward for GSM8K. No low-bit kernel.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from fit import fit_low_rank
from run_ouro_error import (
    QUANT_CONFIGS,
    iter_batches,
    load_eval_tokens,
    load_ouro,
    loop_hidden_states,
    make_loop_ctx,
    one_loop,
    quant_targets,
    quantize_in_place,
    restore_weights,
    stash_weights,
)
from run_ouro_gsm8k import eval_depth_config, load_gsm8k, patch_ouro_cache


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--configs", nargs="+", default=["INT8", "FP8", "INT4"])
    p.add_argument("--loops", type=int, default=8)
    p.add_argument("--rank", type=int, default=64)
    p.add_argument("--gsm-loops", type=int, nargs="+", default=[2, 4, 8])
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--eval-seqs", type=int, default=8)
    p.add_argument("--calib-start", type=int, default=16)
    p.add_argument("--calib-seqs", type=int, default=24)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--gsm-batch-size", type=int, default=16)
    p.add_argument("--n-problems", type=int, default=200)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--skip-gsm", action="store_true")
    return p.parse_args()


def element_rms(x):
    return math.sqrt(float(x.float().pow(2).mean().item()))


def predict(h, u, v, c):
    return (h @ v.to(dtype=h.dtype, device=h.device)) @ u.to(dtype=h.dtype, device=h.device).T + c.to(
        dtype=h.dtype, device=h.device)


def fit_map(h, q, rank):
    """q ≈ (h @ V) @ U^T + c, with U, V from a centered reduced-rank fit."""
    hm = h.mean(0, keepdim=True)
    qm = q.mean(0, keepdim=True)
    u, v = fit_low_rank(h - hm, q - qm, rank)
    c = (qm - (hm @ v) @ u.T).squeeze(0)
    return u.contiguous(), v.contiguous(), c.contiguous()


def quant_copy(targets, stash, cfg):
    restore_weights(targets, stash)
    quantize_in_place(targets, cfg, 128)
    copied = [m.weight.data.detach().clone() for _, m in targets]
    restore_weights(targets, stash)
    return copied


def use_weights(targets, weights):
    for (_, m), w in zip(targets, weights):
        m.weight.data.copy_(w)


def apply_map(h, factor):
    u, v, c = factor
    return h - predict(h, u, v, c)


def collect_loop(model, targets, fp_w, q_w, tokens, factors, batch_size, device):
    """Post-norm quantized state and the injection at the next loop."""
    hs, qs = [], []
    t = len(factors)
    with torch.inference_mode():
        for ids in iter_batches(tokens, batch_size, device):
            ctx = make_loop_ctx(model, ids)
            use_weights(targets, q_w)
            h = ctx["embed"]
            for k in range(t):
                h = apply_map(one_loop(model, h, ctx), factors[k])
            use_weights(targets, fp_w)
            h_fp = one_loop(model, h, ctx)
            use_weights(targets, q_w)
            h_q = one_loop(model, h, ctx)
            hs.append(h_q.float().reshape(-1, h_q.shape[-1]).cpu())
            qs.append((h_q - h_fp).float().reshape(-1, h_q.shape[-1]).cpu())
    return torch.cat(hs, 0), torch.cat(qs, 0)


def fit_factors(model, targets, fp_w, q_w, tokens, loops, rank, batch_size, device):
    factors = []
    for t in range(loops):
        h, q = collect_loop(model, targets, fp_w, q_w, tokens, factors, batch_size, device)
        if h.shape[0] < h.shape[1]:
            raise RuntimeError(f"need at least {h.shape[1]} calib rows, got {h.shape[0]}")
        u, v, c = fit_map(h.to(device), q.to(device), rank)
        pred = predict(h.to(device), u, v, c)
        num = float((pred * q.to(device)).sum().item())
        den = math.sqrt(float(pred.pow(2).sum().item()) * float(q.pow(2).sum().item()))
        cos = num / den if den > 0 else float("nan")
        print(f"  loop {t + 1}: fit cosine {cos:.3f}  "
              f"q rms {element_rms(q):.4f}  pred rms {element_rms(pred):.4f}  "
              f"rows {h.shape[0]}", flush=True)
        factors.append((u.cpu(), v.cpu(), c.cpu()))
        del h, q, pred
        torch.cuda.empty_cache()
    return factors


def corrected_states(model, targets, q_w, ids, factors):
    ctx = make_loop_ctx(model, ids)
    use_weights(targets, q_w)
    h = ctx["embed"]
    out = []
    for factor in factors:
        h = apply_map(one_loop(model, h, ctx), factor)
        out.append(h)
    return out


def eval_error(model, targets, fp_w, q_w, tokens, factors, batch_size, device):
    loops = len(factors)
    acc = [0.0] * loops
    n = [0] * loops
    with torch.inference_mode():
        for ids in iter_batches(tokens, batch_size, device):
            hq = corrected_states(model, targets, q_w, ids, factors)
            use_weights(targets, fp_w)
            hf = loop_hidden_states(model, ids)
            for t in range(loops):
                diff = (hq[t] - hf[t]).float()
                acc[t] += float(diff.pow(2).sum().item())
                n[t] += diff.numel()
    use_weights(targets, fp_w)
    return [math.sqrt(acc[t] / n[t]) for t in range(loops)]


def install_repair(model, factors):
    """Subtract the fitted injection after every UT norm. Reset the loop index each forward."""
    norm = model.model.norm
    orig_norm = norm.forward
    orig_fwd = model.model.forward
    box = {"i": 0, "factors": factors}

    def norm_forward(x):
        y = orig_norm(x)
        i = box["i"]
        box["i"] = i + 1
        factors_now = box["factors"]
        if i >= len(factors_now):
            return y
        u, v, c = factors_now[i]
        return y - predict(y, u, v, c)

    def model_forward(*args, **kwargs):
        box["i"] = 0
        return orig_fwd(*args, **kwargs)

    norm.forward = norm_forward
    model.model.forward = model_forward
    return box


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.8g}" if isinstance(v, float) else v) for k, v in r.items()})


def plot(err_rows, acc_rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    colors = {"INT8": "#1f77b4", "FP8": "#2ca02c", "INT4": "#d62728", "FP": "#111111"}
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.6))
    base = list(csv.DictReader(open(ROOT / "ouro_results" / "ouro_error_vs_loop.csv")))
    for quant in ("INT8", "FP8", "INT4"):
        raw = sorted([r for r in base if r["quant"] == quant], key=lambda r: int(r["loop"]))
        fix = sorted([r for r in err_rows if r["quant"] == quant], key=lambda r: r["loop"])
        axes[0].plot([int(r["loop"]) for r in raw], [float(r["err_rms"]) for r in raw],
                     color=colors[quant], lw=1.2, ls=":", label=f"{quant} before")
        axes[0].plot([r["loop"] for r in fix], [r["err_rms"] for r in fix],
                     color=colors[quant], lw=2, marker="o", label=f"{quant} fitted")
    axes[0].set_title(r"error after subtracting fitted $\widehat{b}(h)$")
    axes[0].set_xlabel("loop")
    axes[0].set_ylabel(r"RMS  $\|h-h_{\mathrm{FP32}}\|$")
    axes[0].set_xticks(range(1, 9))
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=7, ncol=2)

    prev = list(csv.DictReader(open(ROOT / "ouro_results" / "gsm8k_accuracy.csv")))
    for quant in ("FP", "INT8", "FP8", "INT4"):
        raw = sorted([r for r in prev if r["quant"] == quant], key=lambda r: int(r["loops"]))
        axes[1].plot([int(r["loops"]) for r in raw], [100 * float(r["accuracy"]) for r in raw],
                     color=colors[quant], lw=1.2, ls=":", marker="x", label=f"{quant} before")
    for quant in ("INT8", "FP8", "INT4"):
        fix = sorted([r for r in acc_rows if r["quant"] == quant], key=lambda r: r["loops"])
        if not fix:
            continue
        axes[1].plot([r["loops"] for r in fix], [100 * r["accuracy"] for r in fix],
                     color=colors[quant], lw=2, marker="o", label=f"{quant} fitted")
    axes[1].set_title("GSM8K accuracy with the fitted injection")
    axes[1].set_xlabel("loop depth")
    axes[1].set_ylabel("accuracy (%)")
    axes[1].set_xticks([2, 4, 8])
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("needs a CUDA GPU")
    if args.calib_start < args.eval_seqs:
        raise SystemExit("calibration windows overlap the error-eval windows")
    device = torch.device("cuda")
    out = ROOT / "ouro_results"
    out.mkdir(parents=True, exist_ok=True)

    print("loading FP32 model ...", flush=True)
    model, tok = load_ouro(device, args.loops, dtype=torch.float32)
    tokens = load_eval_tokens(
        tok, args.seq_len, args.calib_start + args.calib_seqs, device)
    eval_tokens = tokens[: args.eval_seqs]
    calib_tokens = tokens[args.calib_start: args.calib_start + args.calib_seqs]
    print(f"eval {tuple(eval_tokens.shape)} calib {tuple(calib_tokens.shape)} rank {args.rank}",
          flush=True)

    targets = quant_targets(model, False)
    fp_w = stash_weights(targets)
    err_rows = []
    bank = {}
    for quant in args.configs:
        print(f"=== fit {quant} ===", flush=True)
        q_w = quant_copy(targets, fp_w, QUANT_CONFIGS[quant])
        factors = fit_factors(model, targets, fp_w, q_w, calib_tokens, args.loops,
                              args.rank, args.batch_size, device)
        bank[quant] = factors
        curve = eval_error(model, targets, fp_w, q_w, eval_tokens, factors,
                           args.batch_size, device)
        for t, rms in enumerate(curve, start=1):
            err_rows.append({"quant": quant, "loop": t, "err_rms": rms, "rank": args.rank})
            print(f"  loop {t}: repaired err_rms={rms:.4f}", flush=True)
        write_csv(out / "ouro_fit_b_error.csv", err_rows)
        torch.save(bank, out / "ouro_fit_b.pt")
    use_weights(targets, fp_w)
    del model
    torch.cuda.empty_cache()

    acc_rows = []
    if not args.skip_gsm:
        print("loading BF16 model for GSM8K ...", flush=True)
        model, tok = load_ouro(device, max(args.gsm_loops), dtype=torch.bfloat16)
        patch_ouro_cache(model)
        tok.padding_side = "left"
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        items = load_gsm8k(args.n_problems)
        targets = quant_targets(model, False)
        stash = stash_weights(targets)
        box = install_repair(model, bank[args.configs[0]])
        gsm_args = argparse.Namespace(batch_size=args.gsm_batch_size,
                                      max_new_tokens=args.max_new_tokens)
        for depth in args.gsm_loops:
            model.config.total_ut_steps = depth
            model.model.total_ut_steps = depth
            for quant in args.configs:
                print(f"=== GSM8K {quant} T={depth} ===", flush=True)
                restore_weights(targets, stash)
                quantize_in_place(targets, QUANT_CONFIGS[quant], 128)
                box["factors"] = bank[quant]
                box["i"] = 0
                acc, records = eval_depth_config(model, tok, items, gsm_args, device)
                acc_rows.append({
                    "quant": quant, "loops": depth, "n_problems": len(items),
                    "accuracy": acc, "n_correct": sum(r["ok"] for r in records),
                    "rank": args.rank,
                })
                print(f"  fitted accuracy={acc:.4f}", flush=True)
                write_csv(out / "ouro_fit_b_gsm8k.csv", acc_rows)
        restore_weights(targets, stash)

    plot(err_rows, acc_rows, out / "plots" / "ouro_fit_b.png")
    print("done", flush=True)


if __name__ == "__main__":
    main()
