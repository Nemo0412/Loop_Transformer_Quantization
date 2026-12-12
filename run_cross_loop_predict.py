#!/usr/bin/env python3
"""Oracle test: can the true cross-loop error predict the next loop's error?

BF16 and W4A16 (INT4 weights, BF16 activations) are rolled on the same Ouro
inputs. The error e_t = h_w4_t - h_bf16_t is recorded after every loop.

A linear model e_{t+1} = A e_t + b is fit on calibration sequences. The true
e_t is an analysis-only input: this is not a deployable corrector. Held-out
sequences then answer two questions:

  1. Prediction. How close is A e_t + b to the real e_{t+1}?
  2. Compensation. If that prediction is subtracted from the W4 hidden state,
     does next-token perplexity and accuracy move toward BF16?

Two fits are reported. A per-loop map uses calibration pairs from that same
transition, so a failure is a failure of linearity on new inputs. A shared map
is fit only on the first few loops and applied to later loops, which is the
cross-loop hypothesis e_{t+1} = J e_t + b with one J.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HOME", "/mnt/hdd/lls/hf_home")
os.environ.setdefault("HF_HUB_CACHE", "/mnt/hdd/yf/hf_cache/hub")
os.environ.setdefault("HF_DATASETS_CACHE", "/mnt/hdd/lls/hf_datasets")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from quantize import quantize_weight  # noqa: E402

MODEL_ID = "ByteDance/Ouro-1.4B"
CORE = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
GROUP = 128


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--loops", type=int, default=8)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--calib-seqs", type=int, default=16)
    p.add_argument("--eval-seqs", type=int, default=16)
    p.add_argument("--early", type=int, default=3,
                   help="number of early transitions used to fit the shared map")
    p.add_argument("--ranks", type=int, nargs="+", default=[16, 64])
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out", type=Path, default=ROOT / "predict_results")
    p.add_argument("--smoke", action="store_true")
    return p.parse_args()


def core_linears(model):
    out = []
    for name, m in model.model.layers.named_modules():
        if isinstance(m, torch.nn.Linear) and name.split(".")[-1] in CORE:
            out.append(m)
    return out


def load_ouro(device, loops):
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    cfg = AutoConfig.from_pretrained(MODEL_ID, trust_remote_code=True)
    for k in ("pad_token_id", "bos_token_id", "eos_token_id"):
        if getattr(cfg, k, None) is None:
            setattr(cfg, k, 0)
    cfg.total_ut_steps = loops
    cfg._attn_implementation = "eager"
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, config=cfg, trust_remote_code=True, dtype=torch.bfloat16
    )
    model.config.total_ut_steps = loops
    model.model.total_ut_steps = loops
    model.config._attn_implementation = "eager"
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model.to(device), tok


def load_tokens(tok, seq_len, n):
    from datasets import load_dataset

    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(ds["text"])
    ids = tok(text, return_tensors="pt").input_ids[0]
    n_win = ids.numel() // seq_len
    if n_win < n:
        raise RuntimeError(f"need {n} windows, have {n_win}")
    return ids[: n_win * seq_len].view(n_win, seq_len)[:n]


def make_ctx(model, ids):
    from transformers.masking_utils import create_causal_mask

    embed = model.model.embed_tokens(ids)
    cache_position = torch.arange(ids.shape[1], device=ids.device)
    position_ids = cache_position.unsqueeze(0)
    pos_emb = model.model.rotary_emb(embed, position_ids)
    mask = create_causal_mask(
        config=model.config,
        input_embeds=embed,
        attention_mask=None,
        cache_position=cache_position,
        past_key_values=None,
        position_ids=position_ids,
    )
    return dict(embed=embed, pos_emb=pos_emb, mask=mask,
                position_ids=position_ids, cache_position=cache_position)


def one_loop(model, h, ctx):
    for layer in model.model.layers:
        h = layer(
            h,
            attention_mask=ctx["mask"],
            position_ids=ctx["position_ids"],
            past_key_value=None,
            use_cache=False,
            cache_position=ctx["cache_position"],
            position_embeddings=ctx["pos_emb"],
        )
        if isinstance(h, tuple):
            h = h[0]
    return model.model.norm(h)


def quantize_w4(linears):
    rels = []
    for m in linears:
        w = m.weight.data.float()
        dq, _ = quantize_weight(w, 4, GROUP, "asymmetric")
        rels.append(float((dq - w).norm() / w.norm().clamp(min=1e-8)))
        m.weight.data.copy_(dq.to(m.weight.dtype))
    return sum(rels) / len(rels)


def restore(linears, stash):
    for m, w in zip(linears, stash):
        m.weight.data.copy_(w)


def task_stats(model, h, ids):
    logits = model.lm_head(h[:, :-1, :]).float()
    tgt = ids[:, 1:]
    flat = logits.reshape(-1, logits.shape[-1])
    ce = float(F.cross_entropy(flat, tgt.reshape(-1), reduction="sum"))
    hit = int((flat.argmax(-1) == tgt.reshape(-1)).sum())
    return ce, hit, int(tgt.numel())


def roll(model, seqs, T, device):
    """Hidden state after each loop, stored on CPU as float32, plus task sums."""
    stored = []
    ce = [0.0] * T
    hit = [0] * T
    ntok = [0] * T
    for ids_cpu in seqs:
        ids = ids_cpu.unsqueeze(0).to(device)
        ctx = make_ctx(model, ids)
        h = ctx["embed"]
        loops = []
        for t in range(T):
            h = one_loop(model, h, ctx)
            c, k, n = task_stats(model, h, ids)
            ce[t] += c
            hit[t] += k
            ntok[t] += n
            loops.append(h.detach().float().cpu())
        stored.append(loops)
    return stored, ce, hit, ntok


def stack(trajs, t):
    return torch.cat([tr[t].reshape(-1, tr[t].shape[-1]) for tr in trajs], 0)


def rms(x):
    return math.sqrt(float(x.float().pow(2).mean()))


def rel_and_cos(err, pred):
    resid = err - pred
    rel = rms(resid) / max(rms(err), 1e-12)
    an = err.norm(dim=-1).clamp(min=1e-8)
    bn = pred.norm(dim=-1).clamp(min=1e-8)
    cos = float(((err * pred).sum(-1) / (an * bn)).mean())
    return rel, cos


def pca(X, rank):
    q = min(rank, X.shape[0] - 1, X.shape[1])
    _u, S, V = torch.pca_lowrank(X, q=q, center=False, niter=4)
    V = V[:, :q].contiguous()
    energy = float(S[:q].pow(2).sum() / X.pow(2).sum().clamp(min=1e-12))
    return V, energy


def ridge(X, Y):
    lam = 1e-2 * float(X.pow(2).mean().clamp(min=1e-8)) * X.shape[0]
    A = X.transpose(0, 1) @ X
    A.diagonal().add_(lam)
    return torch.linalg.solve(A, X.transpose(0, 1) @ Y)


def fit_scalar(src, tgt):
    mu_x = src.mean(0)
    mu_y = tgt.mean(0)
    xc = src - mu_x
    yc = tgt - mu_y
    alpha = float((xc * yc).sum() / xc.pow(2).sum().clamp(min=1e-12))
    b = mu_y - alpha * mu_x
    return alpha, b


def apply_scalar(e, alpha, b):
    return alpha * e + b


def fit_lowrank(src, tgt, rank):
    mu_x = src.mean(0)
    mu_y = tgt.mean(0)
    xc = src - mu_x
    yc = tgt - mu_y
    V_in, _ = pca(xc, rank)
    V_out, energy = pca(yc, rank)
    x = xc @ V_in
    y = yc @ V_out
    ones = torch.ones(x.shape[0], 1, device=x.device)
    W = ridge(torch.cat([x, ones], 1), y)
    return {
        "V_in": V_in, "V_out": V_out, "G": W[:-1], "c": W[-1],
        "mu_x": mu_x, "mu_y": mu_y, "tgt_energy": energy,
    }


def apply_lowrank(e, spec):
    x = (e - spec["mu_x"]) @ spec["V_in"]
    y = x @ spec["G"] + spec["c"]
    return spec["mu_y"] + y @ spec["V_out"].transpose(0, 1)


def fit_shared_lowrank(pairs, rank, per_loop_mean):
    """pairs: list of (src [N,D], tgt [N,D], src_mean, tgt_mean) or raw."""
    if per_loop_mean:
        chunks_x, chunks_y = [], []
        for src, tgt, mu_x, mu_y in pairs:
            chunks_x.append(src - mu_x)
            chunks_y.append(tgt - mu_y)
        X = torch.cat(chunks_x, 0)
        Y = torch.cat(chunks_y, 0)
        pool = torch.cat([X, Y], 0)
        V, energy = pca(pool - pool.mean(0), rank)
        x = X @ V
        y = Y @ V
        G = ridge(x, y)
        return {"V": V, "G": G, "c": None, "per_loop": True, "energy": energy}
    src = torch.cat([p[0] for p in pairs], 0)
    tgt = torch.cat([p[1] for p in pairs], 0)
    mu_x = src.mean(0)
    mu_y = tgt.mean(0)
    pool = torch.cat([src - mu_x, tgt - mu_y], 0)
    V, energy = pca(pool - pool.mean(0), rank)
    x = (src - mu_x) @ V
    y = (tgt - mu_y) @ V
    ones = torch.ones(x.shape[0], 1, device=x.device)
    W = ridge(torch.cat([x, ones], 1), y)
    return {"V": V, "G": W[:-1], "c": W[-1], "mu_x": mu_x, "mu_y": mu_y,
            "per_loop": False, "energy": energy}


def apply_shared(e, spec, mu_src, mu_tgt):
    if spec["per_loop"]:
        y = ((e - mu_src) @ spec["V"]) @ spec["G"]
        return mu_tgt + y @ spec["V"].transpose(0, 1)
    y = ((e - spec["mu_x"]) @ spec["V"]) @ spec["G"] + spec["c"]
    return spec["mu_y"] + y @ spec["V"].transpose(0, 1)


def predict_rows(name, spec_kind, spec, traj_e, mus, T, split, device):
    rows = []
    for t in range(T - 1):
        err = stack(traj_e, t + 1).to(device)
        src = stack(traj_e, t).to(device)
        if spec_kind == "zero":
            pred = torch.zeros_like(err)
        elif spec_kind == "mean":
            pred = mus[t + 1].expand_as(err)
        elif spec_kind == "scalar_step":
            alpha, b = spec[t]
            pred = apply_scalar(src, alpha, b)
        elif spec_kind == "lowrank_step":
            pred = apply_lowrank(src, spec[t])
        elif spec_kind == "scalar_shared":
            alpha, b = spec
            pred = apply_scalar(src, alpha, b)
        elif spec_kind == "shared":
            pred = apply_shared(src, spec, mus[t], mus[t + 1])
        else:
            raise ValueError(spec_kind)
        rel, cos = rel_and_cos(err, pred)
        rows.append({
            "split": split,
            "model": name,
            "src_loop": t + 1,
            "dst_loop": t + 2,
            "rel_rms": rel,
            "cosine": cos,
            "rms_err": rms(err),
            "rms_resid": rms(err - pred),
        })
    return rows


def compensate_open(model, seqs, h_bf, h_q, T, device, predict):
    """Subtract the prediction from the uncorrected W4 state. No feedback.

    predict(t, e_prev) -> estimate of e_t. e_prev is the true open-loop error
    of the previous loop, or None for the first loop.
    """
    acc = [dict(sq=0.0, n=0, ce=0.0, hit=0, ntok=0) for _ in range(T)]
    dtype = next(model.parameters()).dtype
    for s, ids_cpu in enumerate(seqs):
        ids = ids_cpu.unsqueeze(0).to(device)
        for t in range(T):
            e_prev = None if t == 0 else (h_q[s][t - 1] - h_bf[s][t - 1]).to(device)
            ehat = predict(t, e_prev)
            h = (h_q[s][t].to(device) - ehat).to(dtype)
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
            "feedback": "open",
        })
    return rows


def closed_loop(model, seqs, h_bf, T, device, correct):
    """correct(t, z, e_prev) -> ehat. e_prev is None at the first loop.
    e_prev is the true corrected-state error, an oracle input.
    """
    acc = [dict(sq=0.0, n=0, ce=0.0, hit=0, ntok=0) for _ in range(T)]
    for s, ids_cpu in enumerate(seqs):
        ids = ids_cpu.unsqueeze(0).to(device)
        ctx = make_ctx(model, ids)
        h = ctx["embed"]
        for t in range(T):
            z = one_loop(model, h, ctx)
            e_prev = None if t == 0 else h.float() - h_bf[s][t - 1].to(device)
            ehat = correct(t, z.float(), e_prev)
            h_next = (z.float() - ehat).to(z.dtype)
            ref = h_bf[s][t].to(device)
            d = h_next.float() - ref
            acc[t]["sq"] += float(d.pow(2).sum())
            acc[t]["n"] += d.numel()
            c, k, n = task_stats(model, h_next, ids)
            acc[t]["ce"] += c
            acc[t]["hit"] += k
            acc[t]["ntok"] += n
            h = h_next
    rows = []
    for t, a in enumerate(acc):
        ce = a["ce"] / a["ntok"]
        rows.append({
            "loop": t + 1,
            "err_rms": math.sqrt(a["sq"] / a["n"]),
            "ppl": math.exp(ce) if ce < 40 else float("inf"),
            "token_acc": a["hit"] / a["ntok"],
            "feedback": "closed",
        })
    return rows


def injection_stats(model, seqs, h_bf, h_q, T, device):
    """Open-loop split e = p + q. q is the fresh injection at this loop."""
    stats = []
    qs = []
    for t in range(T):
        q_rows = []
        p2 = e2 = n = 0.0
        for s, ids_cpu in enumerate(seqs):
            ids = ids_cpu.unsqueeze(0).to(device)
            ctx = make_ctx(model, ids)
            if t == 0:
                h_in = ctx["embed"]
            else:
                h_in = h_bf[s][t - 1].to(device=device, dtype=ctx["embed"].dtype)
            f_clean = one_loop(model, h_in, ctx).float()
            hq = h_q[s][t].to(device)
            hb = h_bf[s][t].to(device)
            e = hq - hb
            q = f_clean - hb
            p = hq - f_clean
            q_rows.append(q.reshape(-1, q.shape[-1]).cpu())
            p2 += float(p.pow(2).sum())
            e2 += float(e.pow(2).sum())
            n += e.numel()
        Q = torch.cat(q_rows, 0)
        qs.append(Q)
        stats.append({
            "loop": t + 1,
            "rms_e": math.sqrt(e2 / n),
            "rms_p": math.sqrt(p2 / n),
            "rms_q": rms(Q),
        })
    return stats, qs


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = []
    seen = set()
    for r in rows:
        for k in r:
            if k not in seen:
                seen.add(k)
                fields.append(k)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def plot(pred_rows, comp_rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.mkdir(parents=True, exist_ok=True)
    want = ["mean", "scalar per-loop", "rank64 per-loop",
            "shared early rank64", "shared early rank64, one b"]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for name in want:
        s = [r for r in pred_rows if r["split"] == "eval" and r["model"] == name]
        if not s:
            continue
        ax.plot([r["dst_loop"] for r in s], [r["rel_rms"] for r in s], marker="o", lw=1.8, label=name)
    ax.axhline(1.0, color="gray", lw=0.8)
    ax.set_xlabel("loop being predicted")
    ax.set_ylabel(r"$\|e-\hat e\| / \|e\|$")
    ax.set_title("Held-out oracle prediction of the W4A16 error")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path / "predict_rel_rms.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    methods = []
    for r in comp_rows:
        if r["method"] not in methods:
            methods.append(r["method"])
    for name in methods:
        s = [r for r in comp_rows if r["method"] == name and r.get("feedback") == "open"]
        if not s:
            continue
        ax.plot([r["loop"] for r in s], [r["ppl"] for r in s], marker="o", lw=1.8, label=name)
    ax.set_xlabel("loop")
    ax.set_ylabel("perplexity")
    ax.set_title("Open-loop oracle compensation on held-out WikiText-2")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path / "compensate_ppl.png", dpi=150)
    plt.close(fig)


def main():
    args = parse_args()
    if args.smoke:
        args.loops = 4
        args.seq_len = 64
        args.calib_seqs = 2
        args.eval_seqs = 2
        args.early = 2
        args.ranks = [8]
    torch.manual_seed(0)
    torch.set_grad_enabled(False)
    device = torch.device(args.device)
    T = args.loops
    t0 = time.time()

    print("loading Ouro-1.4B BF16", flush=True)
    model, tok = load_ouro(device, T)
    linears = core_linears(model)
    stash = [m.weight.data.detach().clone() for m in linears]
    print(f"W4 targets {len(linears)} linears", flush=True)

    tokens = load_tokens(tok, args.seq_len, args.calib_seqs + args.eval_seqs)
    calib = list(tokens[: args.calib_seqs])
    evals = list(tokens[args.calib_seqs:])
    print(f"calib {len(calib)} eval {len(evals)} seq {args.seq_len}", flush=True)

    print("BF16 rollouts", flush=True)
    h_bf_c, ce_c, hit_c, ntok = roll(model, calib, T, device)
    h_bf_e, ce_e, hit_e, ntok_e = roll(model, evals, T, device)
    bf_rows = []
    for t in range(T):
        ce = ce_e[t] / ntok_e[t]
        bf_rows.append({
            "loop": t + 1,
            "ppl": math.exp(min(ce, 40)),
            "token_acc": hit_e[t] / ntok_e[t],
        })
        print(f"  BF16 eval loop {t+1}: ppl {bf_rows[-1]['ppl']:.2f} acc {bf_rows[-1]['token_acc']:.3f}", flush=True)

    print("quantize W4A16", flush=True)
    rel_w = quantize_w4(linears)
    print(f"  mean relative weight error {rel_w:.4f}", flush=True)
    print("W4A16 rollouts", flush=True)
    h_q_c, _, _, _ = roll(model, calib, T, device)
    h_q_e, _, _, _ = roll(model, evals, T, device)

    e_c = [[(h_q_c[s][t] - h_bf_c[s][t]) for t in range(T)] for s in range(len(calib))]
    e_e = [[(h_q_e[s][t] - h_bf_e[s][t]) for t in range(T)] for s in range(len(evals))]

    mus = []
    for t in range(T):
        mus.append(stack(e_c, t).mean(0).to(device))

    print("fitting", flush=True)
    scalar_step = []
    lowrank_step = {r: [] for r in args.ranks}
    early_pairs = []
    all_pairs = []
    early_pairs_raw = []
    all_pairs_raw = []
    for t in range(T - 1):
        src = stack(e_c, t).to(device)
        tgt = stack(e_c, t + 1).to(device)
        scalar_step.append(fit_scalar(src, tgt))
        for r in args.ranks:
            lowrank_step[r].append(fit_lowrank(src, tgt, r))
        packed = (src, tgt, mus[t], mus[t + 1])
        raw = (src, tgt)
        all_pairs.append(packed)
        all_pairs_raw.append(raw)
        if t < args.early:
            early_pairs.append(packed)
            early_pairs_raw.append(raw)
        print(f"  transition {t+1}->{t+2} scalar alpha {scalar_step[-1][0]:.3f}", flush=True)

    # Shared scalar uses one alpha and one bias on the stacked early pairs.
    src_early = torch.cat([p[0] for p in early_pairs_raw], 0)
    tgt_early = torch.cat([p[1] for p in early_pairs_raw], 0)
    scalar_shared = fit_scalar(src_early, tgt_early)
    shared = {}
    for r in args.ranks:
        shared[("early", r, True)] = fit_shared_lowrank(early_pairs, r, True)
        shared[("early", r, False)] = fit_shared_lowrank(early_pairs_raw, r, False)
        shared[("all", r, True)] = fit_shared_lowrank(all_pairs, r, True)

    print("injection split on held-out data", flush=True)
    inj_c, q_c = injection_stats(model, calib, h_bf_c, h_q_c, T, device)
    inj_e, q_e = injection_stats(model, evals, h_bf_e, h_q_e, T, device)
    for t in range(T):
        mu_q = q_c[t].mean(0)
        floor = rms(q_e[t] - mu_q) / max(inj_e[t]["rms_e"], 1e-12)
        inj_e[t]["floor_rel"] = floor
        print(f"  loop {t+1}: rms e {inj_e[t]['rms_e']:.4f} p {inj_e[t]['rms_p']:.4f} "
              f"q {inj_e[t]['rms_q']:.4f} floor {floor:.3f}", flush=True)

    pred_rows = []
    catalog = [
        ("zero", "zero", None),
        ("mean", "mean", None),
        ("scalar per-loop", "scalar_step", scalar_step),
        ("scalar shared-early", "scalar_shared", scalar_shared),
    ]
    for r in args.ranks:
        catalog.append((f"rank{r} per-loop", "lowrank_step", lowrank_step[r]))
        catalog.append((f"shared early rank{r}", "shared", shared[("early", r, True)]))
        catalog.append((f"shared early rank{r}, one b", "shared", shared[("early", r, False)]))
        catalog.append((f"shared all rank{r}", "shared", shared[("all", r, True)]))

    for split, traj in (("calib", e_c), ("eval", e_e)):
        for name, kind, spec in catalog:
            pred_rows += predict_rows(name, kind, spec, traj, mus, T, split, device)

    print("held-out prediction, relative RMS", flush=True)
    for name, _, _ in catalog:
        bits = [f"{r['dst_loop']}:{r['rel_rms']:.3f}" for r in pred_rows
                if r["split"] == "eval" and r["model"] == name]
        print(f"  {name}: {', '.join(bits)}", flush=True)

    def correct_none(t, z, e_prev):
        return torch.zeros_like(z)

    def correct_mean(t, z, e_prev):
        return mus[t].to(z.dtype)

    def correct_scalar(t, z, e_prev):
        if e_prev is None:
            return mus[0]
        alpha, b = scalar_step[t - 1]
        return apply_scalar(e_prev, alpha, b)

    def make_lowrank(rank):
        def correct(t, z, e_prev):
            if e_prev is None:
                return mus[0]
            return apply_lowrank(e_prev, lowrank_step[rank][t - 1])
        return correct

    def make_shared(spec):
        def correct(t, z, e_prev):
            if e_prev is None:
                return mus[0]
            return apply_shared(e_prev, spec, mus[t - 1], mus[t])
        return correct

    r_big = max(args.ranks)
    comp_specs = [
        ("none", correct_none),
        ("mean", correct_mean),
        ("scalar per-loop", correct_scalar),
        (f"rank{r_big} per-loop", make_lowrank(r_big)),
        (f"shared early rank{r_big}", make_shared(shared[("early", r_big, True)])),
        (f"shared early rank{r_big}, one b", make_shared(shared[("early", r_big, False)])),
    ]
    comp_rows = []
    open_predict = {
        "none": lambda t, e_prev: torch.zeros(mus[0].shape, device=device),
        "mean": lambda t, e_prev: mus[t],
        "scalar per-loop": lambda t, e_prev: mus[0] if e_prev is None else apply_scalar(e_prev, *scalar_step[t - 1]),
        "scalar shared-early": lambda t, e_prev: mus[0] if e_prev is None else apply_scalar(e_prev, *scalar_shared),
        f"rank{r_big} per-loop": lambda t, e_prev: mus[0] if e_prev is None else apply_lowrank(e_prev, lowrank_step[r_big][t - 1]),
        f"shared early rank{r_big}": lambda t, e_prev: mus[0] if e_prev is None else apply_shared(e_prev, shared[("early", r_big, True)], mus[t - 1], mus[t]),
    }
    for name, fn in open_predict.items():
        print(f"open-loop compensation {name}", flush=True)
        rows = compensate_open(model, evals, h_bf_e, h_q_e, T, device, fn)
        for r in rows:
            r["method"] = name
            r["ppl_bf16"] = bf_rows[r["loop"] - 1]["ppl"]
            r["acc_bf16"] = bf_rows[r["loop"] - 1]["token_acc"]
            comp_rows.append(r)
        last = rows[-1]
        print(f"  loop {T}: err {last['err_rms']:.4f} ppl {last['ppl']:.2f} acc {last['token_acc']:.3f}",
              flush=True)

    for name, fn in comp_specs:
        print(f"closed loop {name}", flush=True)
        rows = closed_loop(model, evals, h_bf_e, T, device, fn)
        for r in rows:
            r["method"] = name
            r["ppl_bf16"] = bf_rows[r["loop"] - 1]["ppl"]
            r["acc_bf16"] = bf_rows[r["loop"] - 1]["token_acc"]
            comp_rows.append(r)
        last = rows[-1]
        print(f"  loop {T}: err {last['err_rms']:.4f} ppl {last['ppl']:.2f} acc {last['token_acc']:.3f}",
              flush=True)

    restore(linears, stash)
    out = args.out
    write_csv(out / "prediction.csv", pred_rows)
    write_csv(out / "compensation.csv", comp_rows)
    write_csv(out / "injection.csv", inj_e)
    try:
        plot(pred_rows, comp_rows, out / "plots")
    except Exception as exc:
        print(f"plot skipped: {exc}", flush=True)
    print(f"done in {time.time() - t0:.0f}s -> {out}", flush=True)


if __name__ == "__main__":
    main()
