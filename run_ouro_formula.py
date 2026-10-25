#!/usr/bin/env python3
"""Repair Ouro with the recurrence e_{t+1} = J_t r_t + b_t.

b_t is the injection ΔW x at each quantized Linear. The factor of ΔW kept
here is the rank-r map that best matches ΔW x on the activations the layer
actually sees, and it is subtracted inside that layer:

    y <- y - (x @ V) @ U^T

The following layers therefore never propagate that piece, which is the J r
term for the injection just removed. The same factors are shared across UT
steps because the weights are shared. One refit is done on the corrected
activations. No low-bit kernel.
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
    quant_targets,
    quantize_in_place,
    restore_weights,
    stash_weights,
)
from run_ouro_fit_e import load_split_tokens
from run_ouro_gsm8k import eval_depth_config, load_gsm8k, patch_ouro_cache


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--configs", nargs="+", default=["INT8", "FP8", "INT4"])
    p.add_argument("--loops", type=int, default=8)
    p.add_argument("--rank", type=int, default=64)
    p.add_argument("--gsm-loops", type=int, nargs="+", default=[2, 4, 8])
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--eval-seqs", type=int, default=8)
    p.add_argument("--calib-seqs", type=int, default=32)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--gsm-batch-size", type=int, default=16)
    p.add_argument("--n-problems", type=int, default=200)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--skip-gsm", action="store_true")
    return p.parse_args()


def use_weights(targets, weights):
    for (_, m), w in zip(targets, weights):
        m.weight.data.copy_(w)


def quant_copy(targets, stash, cfg):
    restore_weights(targets, stash)
    quantize_in_place(targets, cfg, 128)
    copied = [m.weight.data.detach().clone() for _, m in targets]
    restore_weights(targets, stash)
    return copied


class LayerRepair:
    """Subtract a rank-r piece of ΔW x inside every core Linear."""

    def __init__(self, targets):
        self.targets = targets
        self.factors = [None] * len(targets)
        self.collect = False
        self.correct = False
        self.cxx = None
        self.hooks = []
        for i, (_, mod) in enumerate(targets):
            self.hooks.append(mod.register_forward_hook(self._make_hook(i)))

    def close(self):
        for h in self.hooks:
            h.remove()
        self.hooks.clear()

    def _make_hook(self, index):
        def hook(mod, args, output):
            x = args[0]
            if self.collect and self.cxx is not None:
                flat = x.detach().reshape(-1, x.shape[-1]).float()
                self.cxx[index] += flat.T @ flat
            if self.correct and self.factors[index] is not None:
                v, u = self.factors[index]
                corr = (x @ v.to(dtype=x.dtype, device=x.device)) @ u.to(dtype=x.dtype, device=x.device).T
                return output - corr
            return output
        return hook

    def start_collect(self, device):
        self.cxx = []
        for _, mod in self.targets:
            n = mod.weight.shape[1]
            self.cxx.append(torch.zeros(n, n, device=device, dtype=torch.float32))
        self.collect = True

    def stop_collect(self):
        self.collect = False
        grams = self.cxx
        self.cxx = None
        return grams


def low_rank_injection(delta_w, cxx, rank):
    """Best rank-r map for δ = x @ ΔW^T under the observed x covariance.

    Returns V [in, r], U [out, r] and the fraction of ||ΔW x||^2 kept.
    """
    m = delta_w.T.float().contiguous()
    in_f = m.shape[0]
    diag = cxx.diagonal().mean().clamp(min=1e-8)
    eye = torch.eye(in_f, device=cxx.device, dtype=cxx.dtype)
    ridge = 1e-3
    for _ in range(6):
        try:
            chol = torch.linalg.cholesky(cxx + (ridge * diag) * eye)
            break
        except RuntimeError:
            ridge *= 10
    else:
        raise RuntimeError("activation covariance is not SPD")
    white = chol.T @ m
    q = min(rank, white.shape[0] - 1, white.shape[1] - 1)
    u_w, s, v = torch.svd_lowrank(white, q=q, niter=4)
    vfac = torch.linalg.solve_triangular(chol.T, u_w * s, upper=True)
    total = float(white.pow(2).sum().item())
    kept = float(s.pow(2).sum().item())
    explained = kept / total if total > 0 else float("nan")
    return vfac.contiguous(), v.contiguous(), explained


def fit_factors(model, repair, tokens, delta_ws, rank, batch_size, device, rounds=2):
    factors = [None] * len(delta_ws)
    explained = []
    for rnd in range(rounds):
        repair.factors = factors
        repair.correct = rnd > 0
        repair.start_collect(device)
        with torch.inference_mode():
            for ids in iter_batches(tokens, batch_size, device):
                loop_hidden_states(model, ids)
        grams = repair.stop_collect()
        new_factors = []
        scores = []
        for delta, gram in zip(delta_ws, grams):
            v, u, expl = low_rank_injection(delta, gram, rank)
            new_factors.append((v, u))
            scores.append(expl)
        factors = new_factors
        explained = scores
        mean_expl = sum(scores) / len(scores)
        print(f"  round {rnd + 1}: mean injection energy kept {mean_expl:.3f}", flush=True)
        del grams
        torch.cuda.empty_cache()
    repair.factors = factors
    repair.correct = False
    return factors, explained


def eval_error(model, repair, targets, fp_w, q_w, tokens, batch_size, device, loops):
    acc = [0.0] * loops
    n = [0] * loops
    with torch.inference_mode():
        for ids in iter_batches(tokens, batch_size, device):
            use_weights(targets, q_w)
            repair.correct = True
            hq = loop_hidden_states(model, ids)
            use_weights(targets, fp_w)
            repair.correct = False
            hf = loop_hidden_states(model, ids)
            for t in range(loops):
                diff = (hq[t] - hf[t]).float()
                acc[t] += float(diff.pow(2).sum().item())
                n[t] += diff.numel()
    repair.correct = False
    use_weights(targets, fp_w)
    return [math.sqrt(acc[t] / max(n[t], 1)) for t in range(loops)]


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
        if fix:
            axes[0].plot([r["loop"] for r in fix], [r["err_rms"] for r in fix],
                         color=colors[quant], lw=2, marker="o", label=f"{quant} repaired")
    axes[0].set_title(r"error after subtracting $b=\Delta W x$ inside each layer")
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
    axes[1].set_title("GSM8K accuracy with the same layer correction")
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
    repair = LayerRepair(targets)
    err_rows = []
    bank = {}
    try:
        for quant in args.configs:
            print(f"=== fit {quant} ===", flush=True)
            q_w = quant_copy(targets, fp_w, QUANT_CONFIGS[quant])
            use_weights(targets, q_w)
            delta_ws = [(q - fp).float() for q, fp in zip(q_w, fp_w)]
            factors, explained = fit_factors(
                model, repair, calib_tokens, delta_ws, args.rank, args.batch_size, device)
            bank[quant] = [(v.cpu(), u.cpu()) for v, u in factors]
            repair.factors = factors
            curve = eval_error(model, repair, targets, fp_w, q_w, eval_tokens,
                               args.batch_size, device, args.loops)
            mean_expl = sum(explained) / len(explained)
            for t, rms in enumerate(curve, start=1):
                err_rows.append({
                    "quant": quant, "loop": t, "err_rms": rms,
                    "rank": args.rank, "injection_energy_kept": mean_expl,
                })
                print(f"  loop {t}: repaired err_rms={rms:.4f}", flush=True)
            write_csv(out / "ouro_formula_error.csv", err_rows)
            del delta_ws
            torch.cuda.empty_cache()
    finally:
        repair.close()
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
        repair = LayerRepair(targets)
        gsm_args = argparse.Namespace(batch_size=args.gsm_batch_size,
                                      max_new_tokens=args.max_new_tokens)
        try:
            for depth in args.gsm_loops:
                model.config.total_ut_steps = depth
                model.model.total_ut_steps = depth
                for quant in args.configs:
                    print(f"=== GSM8K {quant} T={depth} ===", flush=True)
                    restore_weights(targets, stash)
                    quantize_in_place(targets, QUANT_CONFIGS[quant], 128)
                    repair.factors = [(v.to(device), u.to(device)) for v, u in bank[quant]]
                    repair.correct = True
                    acc, records = eval_depth_config(model, tok, items, gsm_args, device)
                    acc_rows.append({
                        "quant": quant, "loops": depth, "n_problems": len(items),
                        "accuracy": acc, "n_correct": sum(r["ok"] for r in records),
                        "rank": args.rank,
                    })
                    print(f"  repaired accuracy={acc:.4f}", flush=True)
                    write_csv(out / "ouro_formula_gsm8k.csv", acc_rows)
        finally:
            repair.correct = False
            repair.close()
            restore_weights(targets, stash)

    plot(err_rows, acc_rows, out / "plots" / "ouro_formula.png")
    print("done", flush=True)


if __name__ == "__main__":
    main()
