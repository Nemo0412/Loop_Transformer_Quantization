#!/usr/bin/env python3
"""Repair each Ouro loop by subtracting the mean injection once.

The repaired state is fed into the next loop, so the residual that enters
that loop is 0 and the recurrence adds only the new injection:

    h <- h - b

b is the mean, over held-out tokens and loops, of
q = F(h_fp; Wq) - F(h_fp; W). Its length is left at that mean; it is not
rescaled to the per-token q_rms. The same subtraction is applied inside the
model forward for GSM8K, after the final norm of every UT step.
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

from run_ouro_error import (
    QUANT_CONFIGS,
    iter_batches,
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

SEED = 42


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--configs", nargs="+", default=["INT8", "FP8", "INT4"])
    p.add_argument("--loops", type=int, default=8)
    p.add_argument("--gsm-loops", type=int, nargs="+", default=[2, 4, 8])
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--eval-seqs", type=int, default=8)
    p.add_argument("--calib-start", type=int, default=48)
    p.add_argument("--calib-seqs", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--gsm-batch-size", type=int, default=16)
    p.add_argument("--n-problems", type=int, default=200)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--skip-gsm", action="store_true")
    p.add_argument("--skip-error", action="store_true")
    return p.parse_args()


def element_rms(x):
    return math.sqrt(float(x.float().pow(2).mean().item()))


def estimate_b(model, targets, stash, cfg, tokens, batch_size, device, loops):
    """Mean injection vector, at its natural scale."""
    acc = None
    n = 0
    with torch.inference_mode():
        for ids in iter_batches(tokens, batch_size, device):
            restore_weights(targets, stash)
            ctx = make_loop_ctx(model, ids)
            h = ctx["embed"]
            h_fp = []
            for _ in range(loops):
                h = one_loop(model, h, ctx)
                h_fp.append(h)
            quantize_in_place(targets, cfg, 128)
            base = [ctx["embed"]] + h_fp[:-1]
            for t in range(loops):
                q = (one_loop(model, base[t], ctx) - h_fp[t]).float()
                token_mean = q.mean(dim=(0, 1))
                acc = token_mean if acc is None else acc + token_mean
                n += 1
    restore_weights(targets, stash)
    b = acc / n
    rms = math.sqrt(float(b.pow(2).mean().item()))
    print(f"  mean injection rms {rms:.5f}  token L2 {float(b.norm().item()):.3f}", flush=True)
    return b


def corrected_states(model, ids, b, loops):
    """Subtract b once after every loop. The repaired state enters the next loop."""
    ctx = make_loop_ctx(model, ids)
    h = ctx["embed"]
    b = b.to(device=h.device, dtype=h.dtype)
    out = []
    for _ in range(loops):
        h = one_loop(model, h, ctx) - b
        out.append(h)
    return out


def eval_corrected_error(model, targets, stash, cfg, tokens, b, loops, batch_size, device):
    acc = [0.0] * loops
    n = [0] * loops
    with torch.inference_mode():
        for ids in iter_batches(tokens, batch_size, device):
            quantize_in_place(targets, cfg, 128)
            hq = corrected_states(model, ids, b, loops)
            restore_weights(targets, stash)
            hf = loop_hidden_states(model, ids)
            quantize_in_place(targets, cfg, 128)
            for t in range(loops):
                diff = (hq[t] - hf[t]).float()
                acc[t] += float(diff.pow(2).sum().item())
                n[t] += diff.numel()
    restore_weights(targets, stash)
    return [math.sqrt(acc[t] / n[t]) for t in range(loops)]


def install_repair(model, b):
    """After the final norm of every UT step, subtract b once."""
    norm = model.model.norm
    orig_norm = norm.forward
    box = {"b": b}

    def norm_forward(x):
        y = orig_norm(x)
        return y - box["b"].to(device=y.device, dtype=y.dtype)

    norm.forward = norm_forward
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
                     color=colors[quant], lw=2, marker="o", label=f"{quant} repaired")
    axes[0].set_title("error after subtracting the mean injection once per loop")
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
                     color=colors[quant], lw=2, marker="o", label=f"{quant} repaired")
    axes[1].set_title("GSM8K accuracy with the same subtraction")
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
    device = torch.device("cuda")
    out = ROOT / "ouro_results"
    out.mkdir(parents=True, exist_ok=True)

    err_path = out / "ouro_subtract_b_error.csv"
    b_path = out / "ouro_subtract_b.pt"
    if args.skip_error and err_path.exists() and b_path.exists():
        err_rows = []
        with err_path.open() as fh:
            for row in csv.DictReader(fh):
                err_rows.append({
                    "quant": row["quant"], "loop": int(row["loop"]),
                    "err_rms": float(row["err_rms"]),
                    "b_rms": float(row["b_rms"]),
                })
        b_bank = torch.load(b_path, map_location="cpu", weights_only=True)
        print(f"reusing {err_path.name} and saved b", flush=True)
    else:
        print("loading FP32 model ...", flush=True)
        model, tok = load_ouro(device, args.loops, dtype=torch.float32)
        from run_ouro_error import load_eval_tokens
        tokens = load_eval_tokens(tok, args.seq_len, args.calib_start + args.calib_seqs, device)
        eval_tokens = tokens[: args.eval_seqs]
        calib_tokens = tokens[args.calib_start: args.calib_start + args.calib_seqs]
        print(f"eval {tuple(eval_tokens.shape)} calib {tuple(calib_tokens.shape)}", flush=True)

        targets = quant_targets(model, False)
        stash = stash_weights(targets)

        err_rows = []
        b_bank = {}
        for quant in args.configs:
            print(f"=== {quant} ===", flush=True)
            b = estimate_b(model, targets, stash, QUANT_CONFIGS[quant], calib_tokens,
                           args.batch_size, device, args.loops)
            b_bank[quant] = b.cpu()
            b_rms = element_rms(b)
            curve = eval_corrected_error(model, targets, stash, QUANT_CONFIGS[quant],
                                         eval_tokens, b, args.loops, args.batch_size, device)
            for t, rms in enumerate(curve, start=1):
                err_rows.append({"quant": quant, "loop": t, "err_rms": rms, "b_rms": b_rms})
                print(f"  loop {t}: repaired err_rms={rms:.4f}", flush=True)
            write_csv(err_path, err_rows)
        torch.save(b_bank, b_path)
        restore_weights(targets, stash)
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
        box = install_repair(model, b_bank[args.configs[0]].to(device))
        gsm_args = argparse.Namespace(batch_size=args.gsm_batch_size,
                                      max_new_tokens=args.max_new_tokens)
        for depth in args.gsm_loops:
            model.config.total_ut_steps = depth
            model.model.total_ut_steps = depth
            for quant in args.configs:
                print(f"=== GSM8K {quant} T={depth} ===", flush=True)
                restore_weights(targets, stash)
                quantize_in_place(targets, QUANT_CONFIGS[quant], 128)
                box["b"] = b_bank[quant].to(device)
                acc, records = eval_depth_config(model, tok, items, gsm_args, device)
                acc_rows.append({
                    "quant": quant, "loops": depth, "n_problems": len(items),
                    "accuracy": acc, "n_correct": sum(r["ok"] for r in records),
                    "b_rms": element_rms(b_bank[quant]),
                })
                print(f"  repaired accuracy={acc:.4f}", flush=True)
                write_csv(out / "ouro_subtract_b_gsm8k.csv", acc_rows)
        restore_weights(targets, stash)

    plot(err_rows, acc_rows, out / "plots" / "ouro_subtract_b.png")
    print("done", flush=True)


if __name__ == "__main__":
    main()
