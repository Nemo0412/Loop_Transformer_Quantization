#!/usr/bin/env python3
"""Fit the full per-loop error on calibration text and subtract it.

The target at loop t is the error against the FP trajectory,

    e = h_q - h_FP
    e ≈ (h_q @ V) @ U^T + c

with rank 512 (about a quarter of the 2048-wide state). Each map is fit on
the trajectory that already has the earlier maps applied, so the states match
inference. Calibration is WikiText-2 validation; the error eval stays on a
disjoint test slice. The same maps run inside GSM8K. No low-bit kernel.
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
    p.add_argument("--rank", type=int, default=512)
    p.add_argument("--gsm-loops", type=int, nargs="+", default=[2, 4, 8])
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--eval-seqs", type=int, default=8)
    p.add_argument("--calib-seqs", type=int, default=128)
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


def fit_map(h, e, rank):
    hm = h.mean(0, keepdim=True)
    em = e.mean(0, keepdim=True)
    u, v = fit_low_rank(h - hm, e - em, rank)
    c = (em - (hm @ v) @ u.T).squeeze(0)
    return u.contiguous(), v.contiguous(), c.contiguous()


def fit_scores(pred, target):
    diff = pred - target
    sse = float(diff.pow(2).sum().item())
    sst = float(target.pow(2).sum().item())
    explained = 1.0 - sse / sst if sst > 0 else float("nan")
    num = float((pred * target).sum().item())
    den = math.sqrt(float(pred.pow(2).sum().item()) * sst)
    cosine = num / den if den > 0 else float("nan")
    return cosine, explained


def load_split_tokens(tok, split, seq_len, n_seqs):
    import pyarrow.parquet as pq

    path = ROOT / "data" / "wikitext" / f"wikitext-2-raw-v1-{split}.parquet"
    table = pq.read_table(path, columns=["text"])
    text = "\n\n".join(table.column("text").to_pylist())
    ids = tok(text, return_tensors="pt").input_ids[0]
    n = ids.numel() // seq_len
    windows = ids[: n * seq_len].view(n, seq_len)
    if n_seqs:
        windows = windows[:n_seqs]
    return windows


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
    return h - predict(h, *factor)


def fp_trajectory(model, targets, fp_w, tokens, loops, batch_size, device):
    """FP hidden state after each loop, kept on CPU. One entry per batch."""
    use_weights(targets, fp_w)
    cached = []
    with torch.inference_mode():
        for ids in iter_batches(tokens, batch_size, device):
            hs = loop_hidden_states(model, ids)
            if len(hs) < loops:
                raise RuntimeError(f"FP forward returned {len(hs)} loops, need {loops}")
            cached.append([h.float().cpu() for h in hs[:loops]])
    return cached


def collect_error(model, targets, q_w, tokens, fp_cache, factors, batch_size, device):
    """Quantized state before this loop's correction, and its error vs the FP trajectory."""
    hs, es = [], []
    t = len(factors)
    with torch.inference_mode():
        for ids, fp_hs in zip(iter_batches(tokens, batch_size, device), fp_cache):
            ctx = make_loop_ctx(model, ids)
            use_weights(targets, q_w)
            h = ctx["embed"]
            for k in range(t):
                h = apply_map(one_loop(model, h, ctx), factors[k])
            h_q = one_loop(model, h, ctx)
            e = h_q.float() - fp_hs[t].to(device)
            hs.append(h_q.float().reshape(-1, h_q.shape[-1]).cpu())
            es.append(e.reshape(-1, e.shape[-1]).cpu())
    return torch.cat(hs, 0), torch.cat(es, 0)


def fit_factors(model, targets, q_w, tokens, fp_cache, loops, rank, batch_size, device):
    factors = []
    stats = []
    for t in range(loops):
        h, e = collect_error(model, targets, q_w, tokens, fp_cache, factors, batch_size, device)
        if h.shape[0] < h.shape[1]:
            raise RuntimeError(f"need at least {h.shape[1]} calib rows, got {h.shape[0]}")
        u, v, c = fit_map(h.to(device), e.to(device), rank)
        pred = predict(h.to(device), u, v, c)
        cosine, explained = fit_scores(pred, e.to(device))
        print(f"  loop {t + 1}: cosine {cosine:.3f}  explained {explained:.3f}  "
              f"e rms {element_rms(e):.4f}  pred rms {element_rms(pred):.4f}  "
              f"rows {h.shape[0]}", flush=True)
        factors.append((u.cpu(), v.cpu(), c.cpu()))
        stats.append({"cosine": cosine, "explained": explained,
                      "e_rms": element_rms(e), "pred_rms": element_rms(pred)})
        del h, e, pred
        torch.cuda.empty_cache()
    return factors, stats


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
    norm = model.model.norm
    orig_norm = norm.forward
    orig_fwd = model.model.forward
    box = {"i": 0, "factors": factors}

    def norm_forward(x):
        y = orig_norm(x)
        i = box["i"]
        box["i"] = i + 1
        if i >= len(box["factors"]):
            return y
        return y - predict(y, *box["factors"][i])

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
    axes[0].set_title(r"error after subtracting fitted $e(h)$,  rank 512")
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
    axes[1].set_title("GSM8K accuracy with the fitted full error")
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

    print("loading FP32 model ...", flush=True)
    model, tok = load_ouro(device, args.loops, dtype=torch.float32)
    eval_tokens = load_split_tokens(tok, "test", args.seq_len, args.eval_seqs)
    calib_tokens = load_split_tokens(tok, "validation", args.seq_len, args.calib_seqs)
    print(f"eval {tuple(eval_tokens.shape)} calib {tuple(calib_tokens.shape)} rank {args.rank}",
          flush=True)

    targets = quant_targets(model, False)
    fp_w = stash_weights(targets)
    print("caching FP trajectory ...", flush=True)
    fp_cache = fp_trajectory(model, targets, fp_w, calib_tokens, args.loops,
                             args.batch_size, device)

    err_rows = []
    bank = {}
    for quant in args.configs:
        print(f"=== fit {quant} ===", flush=True)
        q_w = quant_copy(targets, fp_w, QUANT_CONFIGS[quant])
        factors, stats = fit_factors(model, targets, q_w, calib_tokens, fp_cache,
                                     args.loops, args.rank, args.batch_size, device)
        bank[quant] = factors
        curve = eval_error(model, targets, fp_w, q_w, eval_tokens, factors,
                           args.batch_size, device)
        for t, rms in enumerate(curve, start=1):
            row = {"quant": quant, "loop": t, "err_rms": rms, "rank": args.rank}
            row.update(stats[t - 1])
            err_rows.append(row)
            print(f"  loop {t}: held-out err_rms={rms:.4f}", flush=True)
        write_csv(out / "ouro_fit_e_error.csv", err_rows)
        torch.save(bank, out / "ouro_fit_e.pt")
    use_weights(targets, fp_w)
    del model, fp_cache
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
                write_csv(out / "ouro_fit_e_gsm8k.csv", acc_rows)
        restore_weights(targets, stash)

    plot(err_rows, acc_rows, out / "plots" / "ouro_fit_e.png")
    print("done", flush=True)


if __name__ == "__main__":
    main()
