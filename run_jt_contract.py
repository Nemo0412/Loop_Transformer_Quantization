#!/usr/bin/env python3
"""Does J_t stay put across Ouro loops, and can a loop-end block shrink it?

J_t = dF/dh is the map that carries the previous loop's hidden-state error into
the next one: e_{t+1} ≈ J_t e_t + b_t. A block Phi placed on the loop output
replaces that map by DPhi * J_t.

Two different mechanisms get compared, because they are easy to mix up:

  * Change J itself. Phi(z) = z - P(z - mu) left-multiplies J by (I - P).
    This shrinks every direction in P, including whatever part of the real
    hidden state lives there. A scalar Phi(z) = (1 - a) z is the same idea
    with P = I, and it also rescales the residual stream.
  * Change the error, not J. Subtract a running estimate of e. DPhi stays I,
    so a random probe is amplified exactly as before, but the next loop is
    entered with a smaller e, and ||J e|| falls because e fell.

The oracle Phi(z) = h_fp + (1 - a)(z - h_fp) is the ceiling: it needs the
full-precision state, and with a = 1 it deletes the error after every loop.

Metrics, per loop, on WikiText-2 sequences held out from the fit:
  probe_gain     ||J v|| / ||v|| for one fixed random v at every loop
  tang_gain      the same after removing the component along h itself
  prop_gain      ||DPhi (F(h+e) - F(h))|| / ||e|| along the closed-loop error
  err_rms        closed-loop ||h_tilde - h_fp||
  ppl            next-token perplexity of the corrected state
  ppl_on_fp      the same block run on the unmodified FP model (signal damage)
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
SEED = 42
GROUP = 128
CORE = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
QUANTS = {
    "INT8": dict(bits=8),
    "INT4": dict(bits=4),
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--quants", nargs="+", default=["INT8", "INT4"], choices=list(QUANTS))
    p.add_argument("--loops", type=int, default=8)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--calib-seqs", type=int, default=4)
    p.add_argument("--eval-seqs", type=int, default=8)
    p.add_argument("--probes", type=int, default=3)
    p.add_argument("--probe-delta", type=float, default=1e-2)
    p.add_argument("--probe-seqs", type=int, default=2)
    p.add_argument("--ranks", type=int, nargs="+", default=[32, 128])
    p.add_argument("--out", type=Path, default=ROOT / "jt_results")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--smoke", action="store_true")
    return p.parse_args()


def core_linears(model):
    out = []
    for name, m in model.model.layers.named_modules():
        if isinstance(m, torch.nn.Linear) and name.split(".")[-1] in CORE:
            out.append((name, m))
    return out


def copy_weights(targets, stash):
    for (_, m), w in zip(targets, stash):
        m.weight.data.copy_(w)


def quantize_(targets, bits):
    for _, m in targets:
        dequant, _ = quantize_weight(m.weight.data, bits, GROUP, "asymmetric")
        m.weight.data.copy_(dequant)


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
        MODEL_ID, config=cfg, trust_remote_code=True, torch_dtype=torch.float32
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


def sanity_check(model, ids, ctx, loops):
    out = model.model(input_ids=ids, use_cache=False)
    if not (isinstance(out, tuple) and len(out) >= 2):
        raise RuntimeError(f"unexpected Ouro forward return: {type(out)}")
    hs = out[1]
    h = ctx["embed"]
    worst = 0.0
    for t in range(loops):
        h = one_loop(model, h, ctx)
        worst = max(worst, float((h - hs[t]).abs().max()))
    print(f"one_loop vs model.model max abs diff {worst:.3e}", flush=True)
    if worst > 1e-4:
        raise RuntimeError("manual loop does not match Ouro.forward")


def tok_norm(x):
    return x.reshape(-1, x.shape[-1]).norm(dim=-1).mean()


def tok_cos(a, b):
    a = a.reshape(-1, a.shape[-1]).float()
    b = b.reshape(-1, b.shape[-1]).float()
    c = (a * b).sum(-1) / (a.norm(dim=-1).clamp(min=1e-8) * b.norm(dim=-1).clamp(min=1e-8))
    return float(c.mean())


def ce_sum(model, h, ids):
    logits = model.lm_head(h)[:, :-1, :].reshape(-1, model.lm_head.out_features).float()
    targets = ids[:, 1:].reshape(-1)
    return float(F.cross_entropy(logits, targets, reduction="sum")), int(targets.numel())


def blank_acc(T):
    return [dict(sq=0.0, n=0, rel=0.0, reln=0, cos=0.0, cosn=0,
                 ce=0.0, cen=0, pnum=0.0, pden=0.0) for _ in range(T)]


def accum_err(acc, t, h, h_fp):
    d = (h - h_fp).float()
    hf = h_fp.float()
    a = acc[t]
    a["sq"] += float(d.pow(2).sum())
    a["n"] += d.numel()
    dn = d.reshape(-1, d.shape[-1]).norm(dim=-1)
    fn = hf.reshape(-1, hf.shape[-1]).norm(dim=-1).clamp(min=1e-8)
    a["rel"] += float((dn / fn).sum())
    a["reln"] += int(dn.numel())
    hn = h.reshape(-1, h.shape[-1]).float()
    hfn = hf.reshape(-1, hf.shape[-1])
    cos = (hn * hfn).sum(-1) / (hn.norm(dim=-1).clamp(min=1e-8) * hfn.norm(dim=-1).clamp(min=1e-8))
    a["cos"] += float(cos.sum())
    a["cosn"] += int(cos.numel())


def row_from_acc(acc, fp_ce):
    rows = []
    for t, a in enumerate(acc):
        ce = a["ce"] / a["cen"] if a["cen"] else float("nan")
        ce_fp = fp_ce[t]
        rows.append({
            "loop": t + 1,
            "err_rms": math.sqrt(a["sq"] / a["n"]) if a["n"] else float("nan"),
            "rel_err": a["rel"] / a["reln"] if a["reln"] else float("nan"),
            "cosine": a["cos"] / a["cosn"] if a["cosn"] else float("nan"),
            "ppl": math.exp(ce) if ce < 40 else float("inf"),
            "ppl_fp": math.exp(ce_fp) if ce_fp < 40 else float("inf"),
            "prop_gain": math.sqrt(a["pnum"] / a["pden"]) if a["pden"] > 0 else float("nan"),
        })
    return rows


def roll_fp(model, seqs, T, device):
    """Full-precision hidden state after every loop, and per-loop CE sums."""
    stored, ce, cen = [], [0.0] * T, [0] * T
    for ids in seqs:
        ids = ids.unsqueeze(0).to(device)
        ctx = make_ctx(model, ids)
        h = ctx["embed"]
        loops = []
        for t in range(T):
            h = one_loop(model, h, ctx)
            c, n = ce_sum(model, h, ids)
            ce[t] += c
            cen[t] += n
            loops.append(h.detach().float().cpu())
        stored.append(loops)
    fp_ce = [ce[t] / cen[t] for t in range(T)]
    return stored, fp_ce


def project(delta, V):
    return (delta @ V) @ V.transpose(0, 1)


def apply_phi(kind, z, h_fp, pack, rank, shrink, state):
    """Return corrected state. `state` carries the dynamics error estimate."""
    if kind == "none":
        return z, state
    if kind == "scalar":
        return (1.0 - shrink) * z, state
    if kind == "oracle":
        return (1.0 - shrink) * z + shrink * h_fp, state
    if kind == "bias":
        return z - shrink * pack["mu_e"], state
    if kind == "subspace":
        V = pack["V"][rank]
        mu = pack["mu_fp"]
        return z - shrink * project(z - mu, V), state
    if kind == "dynamics":
        step = pack["dyn"][rank]
        if state is None:
            V, W, c, mu_h, mu_e = step["seed"]
            coef = ((z - mu_h) @ V) @ W + c
            ehat = mu_e + coef @ V.transpose(0, 1)
        else:
            V_prev, V, G, c, mu_prev, mu_e = step["trans"]
            coef = ((state - mu_prev) @ V_prev) @ G + c
            ehat = mu_e + coef @ V.transpose(0, 1)
        return z - shrink * ehat, ehat
    raise ValueError(kind)


def dphi_p(kind, p, pack, rank, shrink, t):
    """How Phi changes a difference of loop outputs. Dynamics after loop 0 has DPhi = I."""
    if kind in ("none", "bias"):
        return p
    if kind in ("scalar", "oracle"):
        return (1.0 - shrink) * p
    if kind == "subspace":
        return p - shrink * project(p, pack["V"][rank])
    if kind == "dynamics":
        if t == 0:
            V, W, _, _, _ = pack["dyn"][rank]["seed"]
            # coef = (z @ V) @ W, so a change p in z moves the estimate by (p @ V) @ W @ V^T
            return p - shrink * (((p @ V) @ W) @ V.transpose(0, 1))
        return p
    raise ValueError(kind)


def rollout(model, seqs, h_fps, f_cleans, T, device, kind, pack_loops, rank, shrink, with_fp_target):
    """Closed loop of Phi ∘ F. pack_loops[t] holds the tensors for that loop, on device."""
    acc = blank_acc(T)
    for s, ids_cpu in enumerate(seqs):
        ids = ids_cpu.unsqueeze(0).to(device)
        ctx = make_ctx(model, ids)
        h = ctx["embed"]
        state = None
        for t in range(T):
            z = one_loop(model, h, ctx)
            h_fp = h_fps[s][t].to(device)
            h_next, state = apply_phi(kind, z, h_fp, pack_loops[t], rank, shrink, state)
            if with_fp_target:
                accum_err(acc, t, h_next, h_fp)
            c, n = ce_sum(model, h_next, ids)
            acc[t]["ce"] += c
            acc[t]["cen"] += n
            if f_cleans is not None and t > 0:
                e = h - h_fps[s][t - 1].to(device)
                p = z - f_cleans[s][t].to(device)
                p_out = dphi_p(kind, p, pack_loops[t], rank, shrink, t)
                acc[t]["pnum"] += float(p_out.float().pow(2).sum())
                acc[t]["pden"] += float(e.float().pow(2).sum())
            h = h_next
    return acc


def fit_pca(E, rank):
    # E is already centered.
    mu = E.new_zeros(E.shape[-1])
    X = E
    _, S, Vh = torch.linalg.svd(X, full_matrices=False)
    r = min(rank, Vh.shape[0])
    V = Vh[:r].transpose(0, 1).contiguous()
    total = float(X.pow(2).sum().clamp(min=1e-12))
    captured = float(S[:r].pow(2).sum() / total)
    energy = (S.pow(2).cumsum(0) / total).tolist()
    return V, mu, captured, energy


def ridge(X, Y):
    lam = 1e-3 * float(X.pow(2).mean().clamp(min=1e-8)) * X.shape[0]
    A = X.transpose(0, 1) @ X
    A.diagonal().add_(lam)
    return torch.linalg.solve(A, X.transpose(0, 1) @ Y)


def stack_loop(trajs, t):
    return torch.cat([tr[t].reshape(-1, tr[t].shape[-1]) for tr in trajs], dim=0)


def fit_blocks(h_fp, h_q, ranks, device):
    """Per-loop bias, error PCA, and a low-rank linear error recurrence.

    All tensors returned live on `device`. PCA uses the total state error
    e = h_q - h_fp, which is the direction a loop-end block can actually remove.
    """
    T = len(h_fp[0])
    D = h_fp[0][0].shape[-1]
    mu_e, mu_fp, E, H = [], [], [], []
    for t in range(T):
        e = (stack_loop(h_q, t) - stack_loop(h_fp, t)).float()
        hp = stack_loop(h_fp, t).float()
        E.append(e)
        H.append(hp)
        mu_e.append(e.mean(0).to(device))
        mu_fp.append(hp.mean(0).to(device))

    V = {r: [] for r in ranks}
    capture = {r: [] for r in ranks}
    spectrum = []
    for t in range(T):
        # one SVD, sliced to every requested rank
        centered = (E[t] - E[t].mean(0)).to(device)
        Vmax, _, _, energy = fit_pca(centered, max(ranks))
        spectrum.append(energy)
        total = float(centered.pow(2).sum().clamp(min=1e-12))
        for r in ranks:
            rr = min(r, Vmax.shape[1])
            Vr = Vmax[:, :rr].contiguous()
            V[r].append(Vr)
            capture[r].append(float((centered @ Vr).pow(2).sum() / total))

    dyn = {}
    for r in ranks:
        seed_V = V[r][0]
        # Seed from the quantized state, which is what the block sees at inference.
        hq = (H[0] + E[0]).to(device)
        mu_hq = hq.mean(0)
        x = (hq - mu_hq) @ seed_V
        y = (E[0].to(device) - mu_e[0]) @ seed_V
        ones = torch.ones(x.shape[0], 1, device=device)
        Wfull = ridge(torch.cat([x, ones], dim=1), y)
        seed = (seed_V, Wfull[:-1], Wfull[-1], mu_hq, mu_e[0])
        trans = [None]
        pred_cos = [float("nan")]
        for t in range(1, T):
            Vp, Vc = V[r][t - 1], V[r][t]
            x = (E[t - 1].to(device) - mu_e[t - 1]) @ Vp
            y = (E[t].to(device) - mu_e[t]) @ Vc
            ones = torch.ones(x.shape[0], 1, device=device)
            Wfull = ridge(torch.cat([x, ones], dim=1), y)
            G, c = Wfull[:-1], Wfull[-1]
            trans.append((Vp, Vc, G, c, mu_e[t - 1], mu_e[t]))
            yhat = x @ G + c
            pred_cos.append(tok_cos(yhat, y))
        dyn[r] = {"seed": seed, "trans": trans, "calib_cos": pred_cos}
    return {
        "mu_e": mu_e,
        "mu_fp": mu_fp,
        "V": V,
        "capture": capture,
        "spectrum": spectrum,
        "dyn": dyn,
        "D": D,
    }


def pack_for_loop(fit, t):
    """Slice every per-loop tensor down to loop t."""
    dyn_step = {}
    for r, d in fit["dyn"].items():
        if t == 0:
            dyn_step[r] = {"seed": d["seed"], "trans": None}
        else:
            dyn_step[r] = {"seed": None, "trans": d["trans"][t]}
    return {
        "mu_e": fit["mu_e"][t],
        "mu_fp": fit["mu_fp"][t],
        "V": {r: fit["V"][r][t] for r in fit["V"]},
        "dyn": dyn_step,
    }


def f_clean_traj(model, seqs, h_fps, T, device):
    """F(h_fp entering loop t; current weights). Loop 0 enters from the embedding."""
    out = []
    for s, ids_cpu in enumerate(seqs):
        ids = ids_cpu.unsqueeze(0).to(device)
        ctx = make_ctx(model, ids)
        loops = []
        for t in range(T):
            h_in = ctx["embed"] if t == 0 else h_fps[s][t - 1].to(device)
            loops.append(one_loop(model, h_in, ctx).detach().float().cpu())
        out.append(loops)
    return out


def quant_traj(model, seqs, T, device):
    stored = []
    for ids_cpu in seqs:
        ids = ids_cpu.unsqueeze(0).to(device)
        ctx = make_ctx(model, ids)
        h = ctx["embed"]
        loops = []
        for _ in range(T):
            h = one_loop(model, h, ctx)
            loops.append(h.detach().float().cpu())
        stored.append(loops)
    return stored


def measure_jacobian(model, seqs, h_fps, T, n_probes, delta, device, label, ref_loop):
    """Finite-difference J_t v with the same v at every loop, linearized at h_fp."""
    gen = torch.Generator(device="cpu").manual_seed(SEED)
    gain = [0.0] * T
    tang = [0.0] * T
    radial = [0.0] * T
    in_n = [0.0] * T
    out_n = [0.0] * T
    cos_ref = [0.0] * T
    n_ref = [0] * T
    prop_num = [0.0] * T
    prop_den = [0.0] * T
    inj = [0.0] * T
    n_seq = 0
    n_gain = 0

    for s, ids_cpu in enumerate(seqs):
        ids = ids_cpu.unsqueeze(0).to(device)
        ctx = make_ctx(model, ids)
        base = [ctx["embed"]] + [h_fps[s][t].to(device) for t in range(T - 1)]
        f0 = [one_loop(model, base[t], ctx) for t in range(T)]
        ref_scale = sum(float(tok_norm(b)) for b in base) / T
        n_seq += 1
        for t in range(T):
            in_n[t] += float(tok_norm(base[t]))
            out_n[t] += float(tok_norm(f0[t]))
            if h_fps is not None:
                inj[t] += float(tok_norm(f0[t] - h_fps[s][t].to(device)))

        # open-loop quantized trajectory, for the gain along the real error
        if label != "FP":
            h = ctx["embed"]
            hq = []
            for _ in range(T):
                h = one_loop(model, h, ctx)
                hq.append(h)
            for t in range(1, T):
                e = hq[t - 1] - h_fps[s][t - 1].to(device)
                p = hq[t] - f0[t]
                prop_num[t] += float(p.float().pow(2).sum())
                prop_den[t] += float(e.float().pow(2).sum())

        for _k in range(n_probes):
            v = torch.randn(base[0].shape, generator=gen, dtype=torch.float32)
            v = v.to(device)
            v = v * (delta * ref_scale / float(tok_norm(v)))
            jv = []
            for t in range(T):
                jt = (one_loop(model, base[t] + v, ctx) - f0[t]).float()
                jv.append(jt)
                gain[t] += float(tok_norm(jt)) / float(tok_norm(v))
                h_hat = f0[t].float()
                h_hat = h_hat / h_hat.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                rad = (jt * h_hat).sum(-1, keepdim=True) * h_hat
                radial[t] += float(tok_norm(rad)) / float(tok_norm(v))
                tang[t] += float(tok_norm(jt - rad)) / float(tok_norm(v))
                n_gain += 1 if t == 0 else 0
            ridx = ref_loop - 1
            for t in range(T):
                cos_ref[t] += tok_cos(jv[t], jv[ridx])
                n_ref[t] += 1
        print(f"  jacobian {label} seq {s + 1}/{len(seqs)}", flush=True)

    n_g = max(len(seqs) * n_probes, 1)
    rows = []
    for t in range(T):
        rows.append({
            "quant": label,
            "loop": t + 1,
            "probe_gain": gain[t] / n_g,
            "tang_gain": tang[t] / n_g,
            "radial_gain": radial[t] / n_g,
            "in_norm": in_n[t] / max(n_seq, 1),
            "out_norm": out_n[t] / max(n_seq, 1),
            "scale_ratio": (out_n[t] / in_n[t]) if in_n[t] else float("nan"),
            "cos_to_ref_loop": cos_ref[t] / max(n_ref[t], 1),
            "ref_loop": ref_loop,
            "injection_norm": inj[t] / max(n_seq, 1) if label != "FP" else float("nan"),
            "error_dir_gain": math.sqrt(prop_num[t] / prop_den[t]) if prop_den[t] > 0 else float("nan"),
        })
    return rows


def signal_leak(h_fps, mu_fp, V):
    """Fraction of centered FP energy that lies in the error subspace V."""
    leaks = []
    for t, mu in enumerate(mu_fp):
        H = stack_loop(h_fps, t).float().to(V[t].device)
        d = H - mu
        num = float(project(d, V[t]).pow(2).sum())
        den = float(d.pow(2).sum().clamp(min=1e-12))
        leaks.append(num / den)
    return leaks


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
        for r in rows:
            w.writerow(r)


def plot(jac_rows, block_rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.mkdir(parents=True, exist_ok=True)
    colors = {"FP": "#111111", "INT8": "#1f77b4", "INT4": "#d62728"}

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2))
    for lab in ("FP", "INT8", "INT4"):
        s = [r for r in jac_rows if r["quant"] == lab]
        if not s:
            continue
        xs = [r["loop"] for r in s]
        style = dict(marker="o", color=colors[lab], label=lab, lw=2)
        axes[0].plot(xs, [r["probe_gain"] for r in s], **style)
        axes[0].plot(xs, [r["tang_gain"] for r in s], color=colors[lab], lw=1.2, ls="--", label=None)
        if lab != "FP":
            axes[0].plot(xs, [r["error_dir_gain"] for r in s], color=colors[lab], lw=1.5, ls=":")
        axes[1].plot(xs, [r["cos_to_ref_loop"] for r in s], **style)
    axes[0].axhline(1.0, color="gray", lw=0.8)
    axes[0].set_title(r"gain of $J_t$")
    axes[0].set_ylabel(r"$\|J_t v\|/\|v\|$")
    axes[1].set_title(r"$\cos(J_t v, J_{ref} v)$")
    axes[1].set_ylim(-0.05, 1.05)
    for ax in axes:
        ax.set_xlabel("loop")
        ax.set_xticks(range(1, max(r["loop"] for r in jac_rows) + 1))
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    axes[0].text(0.02, 0.02, "solid probe, dashed tangent, dotted real error",
                 transform=axes[0].transAxes, fontsize=8, va="bottom")
    fig.tight_layout()
    fig.savefig(path / "jt_invariance.png", dpi=150)
    plt.close(fig)

    methods = []
    for r in block_rows:
        if r["method"] not in methods:
            methods.append(r["method"])
    quants = []
    for r in block_rows:
        if r["quant"] not in quants:
            quants.append(r["quant"])
    fig, axes = plt.subplots(2, len(quants), figsize=(5.2 * len(quants), 7.2), squeeze=False)
    cmap = plt.get_cmap("tab10")
    for j, q in enumerate(quants):
        for i, key in enumerate(("err_rms", "ppl")):
            ax = axes[i][j]
            for m_i, m in enumerate(methods):
                s = [r for r in block_rows if r["quant"] == q and r["method"] == m]
                ax.plot([r["loop"] for r in s], [r[key] for r in s],
                        marker="o", lw=1.6, ms=3.5, color=cmap(m_i % 10), label=m)
            ax.set_title(f"{q}: {key}")
            ax.set_xlabel("loop")
            ax.grid(True, alpha=0.3)
            if i == 0:
                ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path / "jt_blocks.png", dpi=150)
    plt.close(fig)


def methods_for(ranks):
    out = [
        ("none", 0, 0.0, False),
        ("scalar", 0, 0.1, True),
        ("bias", 0, 1.0, True),
    ]
    for r in ranks:
        out.append(("subspace", r, 1.0, True))
    out.append(("oracle", 0, 0.5, False))
    out.append(("oracle", 0, 1.0, False))
    out.append(("dynamics", ranks[0], 1.0, True))
    return out


def method_name(kind, rank, shrink):
    if kind == "none":
        return "none"
    if kind == "scalar":
        return f"scalar_{shrink:g}"
    if kind == "bias":
        return "bias"
    if kind == "oracle":
        return f"oracle_{shrink:g}"
    if kind == "subspace":
        return f"subspace_r{rank}"
    if kind == "dynamics":
        return f"dynamics_r{rank}"
    return kind


def main():
    args = parse_args()
    if args.smoke:
        args.loops = 4
        args.seq_len = 64
        args.calib_seqs = 1
        args.eval_seqs = 1
        args.probes = 1
        args.probe_seqs = 1
        args.ranks = [8]
        args.quants = ["INT4"]
    torch.manual_seed(SEED)
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device(args.device)
    T = args.loops
    ref_loop = 4 if T >= 4 else T
    t0 = time.time()

    print("loading Ouro-1.4B FP32", flush=True)
    model, tok = load_ouro(device, T)
    targets = core_linears(model)
    fp_stash = [m.weight.data.detach().clone() for _, m in targets]
    n_params = sum(w.numel() for w in fp_stash)
    print(f"looped linears {len(targets)} params {n_params/1e9:.3f}B", flush=True)

    tokens = load_tokens(tok, args.seq_len, args.calib_seqs + args.eval_seqs)
    calib = list(tokens[: args.calib_seqs])
    evals = list(tokens[args.calib_seqs: args.calib_seqs + args.eval_seqs])
    print(f"tokens calib {len(calib)} eval {len(evals)} seq {args.seq_len}", flush=True)

    ids0 = evals[0].unsqueeze(0).to(device)
    sanity_check(model, ids0, make_ctx(model, ids0), T)

    print("FP trajectories", flush=True)
    h_fp_calib, _ = roll_fp(model, calib, T, device)
    h_fp_eval, fp_ce = roll_fp(model, evals, T, device)

    jac_rows = []
    probe_seqs = evals[: args.probe_seqs]
    probe_fp = h_fp_eval[: args.probe_seqs]
    print("Jacobian at FP weights", flush=True)
    jac_rows += measure_jacobian(
        model, probe_seqs, probe_fp, T, args.probes, args.probe_delta, device, "FP", ref_loop
    )

    block_rows = []
    diag_lines = []
    for qname in args.quants:
        print(f"=== {qname} ===", flush=True)
        copy_weights(targets, fp_stash)
        quantize_(targets, QUANTS[qname]["bits"])
        q_stash = [m.weight.data.detach().clone() for _, m in targets]

        print(" Jacobian at quantized weights, linearized on the FP trajectory", flush=True)
        jac_rows += measure_jacobian(
            model, probe_seqs, probe_fp, T, args.probes, args.probe_delta, device, qname, ref_loop
        )

        print(" fitting blocks on calibration", flush=True)
        h_q_calib = quant_traj(model, calib, T, device)
        fit = fit_blocks(h_fp_calib, h_q_calib, args.ranks, device)
        leaks = {r: signal_leak(h_fp_eval, fit["mu_fp"], fit["V"][r]) for r in args.ranks}
        for t in range(T):
            spec = fit["spectrum"][t]
            def at(k):
                return spec[k - 1] if k <= len(spec) else float("nan")
            diag_lines.append(
                f"{qname} loop {t+1}: error-energy in top "
                f"8/32/128 = {at(8):.3f}/{at(32):.3f}/{at(128):.3f}  "
                + " ".join(f"leak_r{r}={leaks[r][t]:.4f} cap_r{r}={fit['capture'][r][t]:.3f}"
                           for r in args.ranks)
            )
            print("  " + diag_lines[-1], flush=True)
        r0 = args.ranks[0]
        print("  dynamics calib coord-cos " +
              ", ".join(f"{c:.3f}" if c == c else "nan" for c in fit["dyn"][r0]["calib_cos"]),
              flush=True)

        packs = [pack_for_loop(fit, t) for t in range(T)]
        print(" F(h_fp; Wq)", flush=True)
        f_clean = f_clean_traj(model, evals, h_fp_eval, T, device)

        for kind, rank, shrink, damage in methods_for(args.ranks):
            name = method_name(kind, rank, shrink)
            print(f"  rollout {name}", flush=True)
            acc = rollout(model, evals, h_fp_eval, f_clean, T, device,
                          kind, packs, rank, shrink, with_fp_target=True)
            rows = row_from_acc(acc, fp_ce)
            ppl_on_fp = [float("nan")] * T
            if damage:
                copy_weights(targets, fp_stash)
                acc_fp = rollout(model, evals, h_fp_eval, None, T, device,
                                 kind, packs, rank, shrink, with_fp_target=False)
                ppl_on_fp = [math.exp(a["ce"] / a["cen"]) if a["cen"] else float("nan")
                             for a in acc_fp]
                copy_weights(targets, q_stash)
            elif kind == "none":
                ppl_on_fp = [r["ppl_fp"] for r in rows]
            elif kind == "oracle":
                # On the FP model z == h_fp, so the oracle is the identity.
                ppl_on_fp = [r["ppl_fp"] for r in rows]
            for r, p_fp in zip(rows, ppl_on_fp):
                r.update({
                    "quant": qname,
                    "method": name,
                    "kind": kind,
                    "rank": rank,
                    "shrink": shrink,
                    "ppl_on_fp": p_fp,
                    "error_capture": fit["capture"][rank][r["loop"] - 1] if rank in fit["capture"] else float("nan"),
                    "signal_leak": leaks[rank][r["loop"] - 1] if rank in leaks else float("nan"),
                })
                block_rows.append(r)
            last = rows[-1]
            print(f"    loop{T}: err {last['err_rms']:.4f}  ppl {last['ppl']:.2f}  "
                  f"prop_gain {last['prop_gain']:.3f}  ppl_on_fp {ppl_on_fp[-1]:.2f}",
                  flush=True)
        del q_stash
        copy_weights(targets, fp_stash)
        torch.cuda.empty_cache()

    out = args.out
    write_csv(out / "jt_invariance.csv", jac_rows)
    write_csv(out / "jt_blocks.csv", block_rows)
    try:
        plot(jac_rows, block_rows, out / "plots")
        print(f"plots in {out / 'plots'}", flush=True)
    except Exception as exc:
        print(f"plot skipped: {exc}", flush=True)

    report = [f"# J_t contraction on Ouro-1.4B", "",
              f"seq {args.seq_len}, calib {args.calib_seqs}, eval {args.eval_seqs}, "
              f"probes {args.probes}, ranks {args.ranks}.", ""]
    report.append("## Jacobian")
    report.append("")
    report.append("| quant | loop | probe gain | tang gain | cos to ref | error-dir gain |")
    report.append("|---|---:|---:|---:|---:|---:|")
    for r in jac_rows:
        report.append(
            f"| {r['quant']} | {r['loop']} | {r['probe_gain']:.3f} | {r['tang_gain']:.3f} | "
            f"{r['cos_to_ref_loop']:.3f} | {r['error_dir_gain']:.3f} |"
        )
    report += ["", "## Loop-end blocks, last loop", ""]
    report.append("| quant | method | err rms | ppl | ppl on FP | prop gain |")
    report.append("|---|---|---:|---:|---:|---:|")
    for r in block_rows:
        if r["loop"] != T:
            continue
        report.append(
            f"| {r['quant']} | {r['method']} | {r['err_rms']:.4f} | {r['ppl']:.2f} | "
            f"{r['ppl_on_fp']:.2f} | {r['prop_gain']:.3f} |"
        )
    report += ["", "## Error subspace", ""] + diag_lines
    (out / "report.md").write_text("\n".join(report) + "\n")
    print(f"done in {time.time() - t0:.0f}s, results in {out}", flush=True)


if __name__ == "__main__":
    main()
