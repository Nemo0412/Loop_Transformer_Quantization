"""One interface over seven pretrained looped LMs.

    ids -> embed -> [shared core] x T -> readout -> logits

`LoopModel.rollout` drives the loop by hand, so an experiment can swap the weights used at
each loop, or intercept the K/V written at each loop, without touching the remote model code.
"""
from __future__ import annotations

import os

os.environ.setdefault("HF_HOME", "/mnt/hdd/lls/hf_home")
os.environ.setdefault("HF_HUB_CACHE", "/mnt/hdd/yf/hf_cache/hub")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
import torch.nn.functional as F

DATA = os.environ.get("LOOPQUANT_DATA", "/mnt/ssd_ext/lls/loopquant_data")
MODELS = {
    "think14": dict(id="ByteDance/Ouro-1.4B-Thinking", family="ouro", T=4, mem=12),
    "think26": dict(id="ByteDance/Ouro-2.6B-Thinking", family="ouro", T=4, mem=16, small_batch=True),
    "ouro1.4b": dict(id="ByteDance/Ouro-1.4B", family="ouro", T=4, mem=6),
    "ouro2.6b": dict(id="ByteDance/Ouro-2.6B", family="ouro", T=4, mem=7, small_batch=True),
    "rllama1.4b": dict(id=f"{DATA}/rllama", family="raven", T=32, mem=6),
    "huginn3.5b": dict(id="tomg-group-umd/huginn-0125", family="raven", T=32, mem=8.2, small_batch=True),
    "loopedmoe8.8b": dict(id=f"{DATA}/loopedlm", family="loopedlm", T=8, mem=30),
}


class LoopModel:
    def __init__(self, name, device="cuda:0", mem_gb=None):
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

        spec = MODELS[name].copy()
        if os.path.isfile(f"{DATA}/models/{name}/config.json"):
            spec["id"] = f"{DATA}/models/{name}"
        self.name, self.family = name, spec["family"]
        self.match_native = name == "think26"
        if self.match_native and torch.device(device).type == "cuda":
            # Keep fused attention dispatch consistent between native, hooks and plain forwards.
            torch.backends.cuda.enable_cudnn_sdp(False)
        self.T = int(os.environ.get("LOOPQUANT_T", spec["T"]))  # LOOPQUANT_T: run with another number of loops
        self.device = torch.device(device)
        if self.device.type == "cuda":  # the GPUs are shared with other jobs: never grow past mem_gb
            mem_gb = mem_gb or float(os.environ.get("LOOPQUANT_MEM_GB", 0)) or spec["mem"]
            total = torch.cuda.get_device_properties(self.device).total_memory
            torch.cuda.set_per_process_memory_fraction(min(0.97, mem_gb * 2**30 / total), self.device)
        if self.family == "loopedlm":
            from transformers import PreTrainedTokenizerFast

            from . import loopedlm

            self.tok = PreTrainedTokenizerFast(tokenizer_file=f"{spec['id']}/tokenizer/tokenizer.json", bos_token="<|begin_of_text|>", eos_token="<|endoftext|>")
            self.m = loopedlm.load(spec["id"]).eval().to(self.device)
            for p in self.m.parameters():
                p.requires_grad_(False)
            self.blocks = list(self.m.core)
            self.groups = [("adapter", self.m.adapter)] + [(f"core{i}", b) for i, b in enumerate(self.blocks)]
            return self._finish()
        # Transformers 4.55 derives the import package from the folder name.
        # Use a job-local alias without dots so relative Python imports resolve.
        if "." in os.path.basename(spec["id"]) and os.path.isdir(spec["id"]):
            from pathlib import Path
            import tempfile
            alias=Path(tempfile.mkdtemp())/name.replace(".","_")
            alias.symlink_to(Path(spec["id"]).resolve(),target_is_directory=True)
            spec["id"]=str(alias)
        self.tok = AutoTokenizer.from_pretrained(spec["id"], trust_remote_code=True)
        cfg = AutoConfig.from_pretrained(spec["id"], trust_remote_code=True)
        kw = dict(config=cfg, trust_remote_code=True, torch_dtype=torch.bfloat16)
        if self.family == "ouro":
            for k in ("pad_token_id", "bos_token_id", "eos_token_id"):
                if getattr(cfg, k, None) is None:
                    setattr(cfg, k, 0)
            kw["attn_implementation"] = "sdpa"
        self.m = AutoModelForCausalLM.from_pretrained(spec["id"], **kw).eval()
        for p in self.m.parameters():
            p.requires_grad_(False)
        self.m.to(self.device)
        if self.family == "ouro":
            self.blocks = list(self.m.model.layers)
            self.groups = [(f"layer{i}", b) for i, b in enumerate(self.blocks)]
        else:
            tr = self.m.transformer
            if hasattr(self.m, "_precompute_freqs_cis") and not hasattr(self.m,"rotary_emb"):  # .to(bf16) at load time would corrupt RoPE
                f = self.m._precompute_freqs_cis()
                self.m.freqs_cis = f.float().to(self.device)
            self.blocks = list(tr.core_block)
            self.groups = [("adapter", tr.adapter)] + [(f"core{i}", b) for i, b in enumerate(self.blocks)]
        self._finish()

    def _finish(self):
        self.bos = None if self.family == "ouro" else self.tok.bos_token_id
        self.linears = []  # looped Linear modules only; everything else stays BF16
        for g, mod in self.groups:
            for n, s in mod.named_modules():
                if isinstance(s, torch.nn.Linear):
                    self.linears.append((f"{g}.{n}" if n else g, s))
        # Every weight variant stays in pinned host memory and the active one is copied into the
        # single set of GPU buffers: a precision switch costs a copy, not GPU memory.
        self.offload = self.device.type == "cuda"
        self.live = "fp"
        self.variants = {}
        self.add_variant("fp", {n: s.weight.data for n, s in self.linears})

    def sites(self, group=None):
        """Lists of looped Linear modules that read the same tensor, so they can share one Hessian."""
        out = []
        for g, _ in self.groups:
            if group and g != group:
                continue
            names = [n for n, _ in self.linears if n == g or n.startswith(g + ".")]
            end = lambda *k: [n for n in names if n.split(".")[-1] in k]
            if self.family == "ouro":
                out += [end("q_proj", "k_proj", "v_proj"), end("o_proj"), end("gate_proj", "up_proj"), end("down_proj")]
            elif self.family == "loopedlm" and g != "adapter":
                out += [end("wq", "wk", "wv"), end("wo")]
                for i in range(len(self.blocks[0].experts)):
                    out += [[f"{g}.experts.{i}.w1", f"{g}.experts.{i}.w3"], [f"{g}.experts.{i}.w2"]]
            else:
                out += [[n] for n in names]
        return out

    @staticmethod
    def kind(name):
        """The role of a looped Linear module, with the same names for every model."""
        e = name.split(".")[-1]
        if name.startswith("adapter"):
            return "adapter"
        if e in ("q_proj", "k_proj", "v_proj", "Wqkv", "wq", "wk", "wv"):
            return "attention in"
        if e in ("gate_proj", "up_proj", "fc", "w1", "w3"):
            return "MLP in"
        return "MLP out" if e in ("down_proj", "w2") or ".mlp." in name else "attention out"

    # ---- weights -------------------------------------------------------------------------
    def add_variant(self, name, weights):
        put = (lambda w: w.to("cpu", torch.bfloat16).pin_memory()) if self.offload else (lambda w: w.to(self.device, torch.bfloat16))
        self.variants[name] = {n: put(weights[n]) for n, _ in self.linears}
        if self.live == name and name != "fp":
            self.live = None

    def drop_variant(self, *names):
        for n in names:
            self.variants.pop(n, None)
        torch.cuda.empty_cache()

    def use(self, variant):
        if self.live == variant: return
        w = self.variants[variant]
        if self.offload:
            if self.live != variant:
                for n, s in self.linears:
                    s.weight.data.copy_(w[n], non_blocking=True)
                torch.cuda.synchronize(self.device)
        else:
            for n, s in self.linears:
                s.weight.data = w[n]
        self.live = variant

    # ---- forward -------------------------------------------------------------------------
    def begin(self, ids, seed=0, pos=0, cache=None, mask=None, position_ids=None):
        """Everything before the loop. Returns (h0, ctx)."""
        n = ids.shape[1]
        if position_ids is None:
            position_ids = torch.arange(pos, pos + n, device=ids.device)[None]
        if self.family == "ouro":
            h = self.m.model.embed_tokens(ids)
            if getattr(self, "match_native", False) and mask is None and cache is None:
                from transformers.masking_utils import create_causal_mask
                mask = create_causal_mask(config=self.m.config, input_embeds=h,
                    attention_mask=None, cache_position=position_ids[0],
                    past_key_values=None, position_ids=position_ids)
            return h, dict(rope=self.m.model.rotary_emb(h, position_ids), mask=mask,
                           pos_ids=position_ids)
        m = self.m
        if self.family == "loopedlm":
            position_ids = position_ids.expand(ids.shape)
            ctx = dict(rope=m.rope(position_ids), mask=mask, outer=cache)  # outer: plain cache of the prelude and coda
            e = m.embed(ids)
            for i, b in enumerate(m.prelude):
                e = b(e, ctx["rope"], i, mask, cache)
            return m.state0(e, position_ids), dict(ctx, e=e)
        e = m.transformer.wte(ids)
        if m.emb_scale != 1:
            e = e * m.emb_scale
        rope = m.rotary_emb(e, position_ids) if hasattr(m, "rotary_emb") else m.freqs_cis[:, pos:pos + n]
        for i,b in enumerate(m.transformer.prelude):
            e = b(e, rope, i, None, cache)
        # Raven models start from random noise: fix it so FP and quantized runs share it.
        torch.manual_seed(1234 + seed)
        return m.initialize_state(e), dict(rope=rope, e=e, outer=cache)

    def loop(self, h, ctx, t, kv=None):
        if kv is not None:
            kv.loop = t
        if self.family == "ouro":
            extra = {}
            step = 0  # Cache hooks expect local layer indices and already track the loop.
            if getattr(self, "match_native", False):
                extra = dict(position_ids=ctx["pos_ids"], cache_position=ctx["pos_ids"][0])
                if kv is None:
                    step = t
            for i, b in enumerate(self.blocks):
                h = b(h, attention_mask=ctx["mask"], past_key_value=kv, use_cache=False,
                      position_embeddings=ctx["rope"], current_ut=step, **extra)
                h = h[0] if isinstance(h, tuple) else h
            return self.m.model.norm(h)
        if self.family == "loopedlm":
            h = self.m.inject(h, ctx["e"])
            for i, b in enumerate(self.blocks):
                h = b(h, ctx["rope"], i, ctx["mask"], kv)
            return h
        h = self.m.transformer.adapter(torch.cat([h, ctx["e"]], -1))
        for i, b in enumerate(self.blocks):
            h = b(h, ctx["rope"], i, None, kv)
        return h

    def readout(self, h, ctx):
        """Hidden state just before lm_head."""
        if self.family == "ouro":
            return h
        if self.family == "loopedlm":
            for i, b in enumerate(self.m.coda):
                h = b(h, ctx["rope"], len(self.m.prelude) + i, ctx["mask"], ctx["outer"])
            return self.m.final_norm(h)
        tr = self.m.transformer
        if self.name.startswith("huginn"):
            h = tr.ln_f(h)
        for i,b in enumerate(tr.coda):
            h = b(h, ctx["rope"], len(tr.prelude)+i, None, ctx["outer"])
        return tr.ln_f(h)

    def rollout(self, ids, schedule="fp", T=None, seed=0, kv=None, on_loop=None, h0=None, start=0):
        """schedule: a variant name, or a list of T variant names (one per loop)."""
        T = T or self.T
        sched = [schedule] * T if isinstance(schedule, str) else list(schedule)
        h, ctx = self.begin(ids, seed)
        if h0 is not None:
            h = h0
        cur = None
        for t in range(start, T):
            if sched[t] != cur:
                cur = sched[t]
                self.use(cur)
            h = self.loop(h, ctx, t, kv)
            if on_loop is not None:
                on_loop(t, h, ctx)
        return h, ctx

    def nll(self, hidden, ids, mask=None):
        """Per-sequence (sum nll, n tokens, n correct)."""
        out = []
        for i in range(ids.shape[0]):
            tgt, ce, ok = ids[i, 1:], [], []
            for h, y in zip(hidden[i, :-1].split(256), tgt.split(256)):  # logits in pieces: a smaller memory peak
                lg = self.m.lm_head(h).float()
                ce.append(F.cross_entropy(lg, y, reduction="none"))
                ok.append((lg.argmax(-1) == y).float())
            ce, ok = torch.cat(ce), torch.cat(ok)
            m = torch.ones_like(ce) if mask is None else mask[i, 1:].float()
            out.append((float((ce * m).sum()), int(m.sum()), int((ok * m).sum())))
        return out
