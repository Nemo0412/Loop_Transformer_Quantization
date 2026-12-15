"""LoopedLM MoE-Huginn (IFM, arXiv 2610.23036) in plain PyTorch, inference only.

8 prelude layers, 12 looped layers x 8, 8 coda layers; grouped-query attention and 25 experts with top-2
sigmoid routing. Written from the released config and checkpoint so that no FlashAttention 3 is needed.
"""
import json
import math
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch import nn


class RMSNorm(nn.Module):
    def __init__(self, d, eps):
        super().__init__()
        self.weight, self.eps = nn.Parameter(torch.zeros(d)), eps  # stored as an offset from 1

    def forward(self, x):
        y = x.float()
        return (y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps) * (self.weight.float() + 1)).type_as(x)


class Expert(nn.Module):
    def __init__(self, d, inter):
        super().__init__()
        self.w1, self.w2, self.w3 = nn.Linear(d, inter, bias=False), nn.Linear(inter, d, bias=False), nn.Linear(d, inter, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        d, self.h, self.kv, self.hd, self.topk = c.model_dim, c.num_heads, c.num_kv_heads, c.head_dim, c.num_activated_experts
        self.attn_norm, self.moe_norm = RMSNorm(d, c.rmsnorm_eps), RMSNorm(d, c.rmsnorm_eps)
        self.wq, self.wk, self.wv = nn.Linear(d, self.h * self.hd, bias=False), nn.Linear(d, self.kv * self.hd, bias=False), nn.Linear(d, self.kv * self.hd, bias=False)
        self.wo = nn.Linear(self.h * self.hd, d, bias=False)
        self.router = nn.Parameter(torch.empty(c.num_experts, d))  # not an nn.Linear: the router stays BF16
        self.experts = nn.ModuleList(Expert(d, c.expert_inter_dim) for _ in range(c.num_experts))

    def forward(self, x, rope, idx, mask=None, cache=None):
        b, n, _ = x.shape
        y = self.attn_norm(x)
        q, k, v = [f(y).view(b, n, -1, self.hd) for f in (self.wq, self.wk, self.wv)]
        q, k = [torch.view_as_real(torch.view_as_complex(z.float().unflatten(-1, (-1, 2))) * rope).flatten(-2).type_as(z) for z in (q, k)]
        q, k, v = [z.transpose(1, 2) for z in (q, k, v)]
        if cache is not None:
            k, v = cache.update(k, v, idx)
        k, v = [z.repeat_interleave(self.h // self.kv, 1) for z in (k, v)]
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=mask is None and n > 1)
        x = x + self.wo(a.transpose(1, 2).flatten(2))
        y = self.moe_norm(x).flatten(0, 1)
        s, e = torch.sigmoid((y @ self.router.T).float()).topk(self.topk, -1)
        s = (s / s.sum(-1, keepdim=True)).type_as(y)
        out = torch.zeros_like(y)
        for i, f in enumerate(self.experts):
            tok, slot = torch.where(e == i)
            if tok.numel():
                out = out.index_add(0, tok, f(y[tok]) * s[tok, slot, None])
        return x + out.view_as(x)


class MoEHuginn(nn.Module):
    def __init__(self, path):
        super().__init__()
        c = SimpleNamespace(**json.load(open(f"{path}/config.json"))["model"])
        assert c.huginn_input_injection == "diagonal" and c.huginn_state_init == "normal" and not c.qknorm and not c.num_shared_experts
        self.config, d = c, c.model_dim
        self.embed, self.layers = nn.Embedding(c.vocab_size, d), nn.ModuleList(Block(c) for _ in range(c.num_layers))
        self.adapter, self.A_log, self.dt_bias = nn.Linear(d, d, bias=False), nn.Parameter(torch.empty(d)), nn.Parameter(torch.empty(d))
        self.final_norm, self.lm_head = RMSNorm(d, c.rmsnorm_eps), nn.Linear(d, c.vocab_size, bias=False)
        a, b = c.huginn_prelude_layers, c.huginn_prelude_layers + c.huginn_recurrent_layers
        self.prelude, self.core, self.coda = [list(self.layers)[i:j] for i, j in ((0, a), (a, b), (b, None))]  # plain lists: not registered twice

    def rope(self, pos):
        f = self.config.rope_base ** -(torch.arange(0, self.config.rope_head_dim, 2, device=pos.device).float() / self.config.rope_head_dim)
        a = pos.float()[..., None] * f
        return torch.polar(torch.ones_like(a), a)[:, :, None]  # batch, token, 1 head, dim / 2

    def state0(self, e, pos):
        """The deterministic N(0, 1/d) stand-in that the authors use at evaluation, for batch row 0."""
        d = e.shape[-1]
        x = torch.arange(d, device=e.device).float() * 0.013579 + pos.float()[..., None] * 0.021713 + 0.123457
        u = torch.sin(x) * 43758.5453123
        u = (u - u.floor()).clamp(1e-6, 1 - 1e-6)
        return (torch.erfinv(2 * u - 1) * math.sqrt(2 / d)).expand_as(e).type_as(e)

    def inject(self, h, e):
        dt = F.softplus(self.dt_bias.float())
        return h * torch.exp(-dt * torch.exp(self.A_log.float())).type_as(h) + dt.type_as(h) * self.adapter(e)


def load(path):
    from safetensors import safe_open

    with torch.device("meta"):
        m = MoEHuginn(path)
    n, sd = m.config.num_experts, {}
    ren = {"attention.norm.weight": "attn_norm.weight", "moe.norm.weight": "moe_norm.weight", "moe.router.weight": "router"}
    top = {"embed.weight": "embed.weight", "input_injection.A_log": "A_log", "input_injection.dt_bias": "dt_bias", "input_injection.input_adapter.weight": "adapter.weight",
           "output.final_norm.weight": "final_norm.weight", "output.output.weight": "lm_head.weight"}
    for f in sorted(set(json.load(open(f"{path}/model.safetensors.index.json"))["weight_map"].values())):
        with safe_open(f"{path}/{f}", "pt") as s:
            for k in s.keys():
                w = s.get_tensor(k)
                if k in top:
                    sd[top[k]] = w
                    continue
                _, i, r = k.split(".", 2)
                if r.startswith("moe.experts."):
                    for j, part in enumerate(w.chunk(n)):  # the experts are stacked along the rows
                        sd[f"layers.{i}.experts.{j}.w{r[-1]}.weight"] = part.clone()
                else:
                    sd[f"layers.{i}." + (ren.get(r) or r.replace("attention.", ""))] = w
    m.load_state_dict({k: v.to(torch.bfloat16) for k, v in sd.items()}, strict=True, assign=True)
    return m
