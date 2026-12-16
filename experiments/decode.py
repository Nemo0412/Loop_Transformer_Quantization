from contextlib import contextmanager
from unittest.mock import patch
import torch
import torch.nn.functional as F
from loopquant import kv

@contextmanager
def padded_attention(lm,mask):
    # Raven uses BlockMask for its optional mask. Apply the dense padding
    # mask only at SDPA during this single-threaded decoding forward.
    if lm.family!="raven" or mask.shape[0]==1:
        yield
        return
    sdpa=F.scaled_dot_product_attention
    def masked(q,k,v,**kw):
        kw.update(attn_mask=mask,is_causal=False)
        return sdpa(q,k,v,**kw)
    with patch.object(F,"scaled_dot_product_attention",masked):
        yield

class GenCache:
    """Growing K/V store. New tokens pass through the same per-loop codec as in Exp 4."""

    def __init__(self, codec):
        self.codec, self.s = codec or kv.KVHook(), {}

    loop = property(lambda self: self.codec.loop, lambda self, t: setattr(self.codec, "loop", t))

    def update(self, k, v, idx, *_, **__):
        k, v = self.codec.update(k, v, idx)
        key = (self.codec.loop, int(idx))
        if key not in self.s:  # first call is the prompt: reserve room for the answer once, so memory never grows
            self.s[key] = [x.new_empty(x.shape[0], x.shape[1], x.shape[2] + 256, x.shape[3]) for x in (k, v)] + [0]
        buf = self.s[key]
        i, j = buf[2], buf[2] + k.shape[2]
        buf[0][:, :, i:j], buf[1][:, :, i:j], buf[2] = k, v, j
        return buf[0][:, :, :j], buf[1][:, :, :j]


@torch.inference_mode()
def generate(lm,prompts, sched, codec, start):
    T=lm.T
    sched = [sched] * T if isinstance(sched, str) else sched
    enc = [([lm.bos] if lm.bos is not None else []) + lm.tok(p, add_special_tokens=False).input_ids for p in prompts]
    outer = GenCache(None)  # prelude and coda of the MoE model; the Ouro models have none
    n = max(map(len, enc))
    ids = torch.zeros(len(enc), n, dtype=torch.long, device=lm.device)
    att = torch.zeros(len(enc), n, dtype=torch.bool, device=lm.device)
    for i, e in enumerate(enc):
        ids[i, n - len(e):], att[i, n - len(e):] = torch.tensor(e, device=lm.device), True
    cache, out = GenCache(codec() if codec else None), [[] for _ in enc]
    done, txt = [False] * len(enc), [""] * len(enc)
    pos = (att.long().cumsum(1) - 1).clamp(min=0)
    eye = torch.eye(n, dtype=torch.bool, device=lm.device)
    mask = (torch.ones(n, n, dtype=torch.bool, device=lm.device).tril() & att[:, None, :] | eye)[:, None]
    cur = ids
    for step in range(256):
        offset=0 if step==0 else n+step-1
        with padded_attention(lm,mask):
            h, ctx = lm.begin(cur, seed=start*256+step, pos=offset,position_ids=pos,mask=mask,cache=outer)
            for t in range(T):
                lm.use(sched[t])
                h = lm.loop(h, ctx, t, cache)
            nxt = lm.m.lm_head(lm.readout(h, ctx)[:, -1]).argmax(-1)
        for i, x in enumerate(nxt.tolist()):
            if not done[i]:
                out[i].append(x)
                txt[i] = lm.tok.decode(out[i])
                done[i] = "Question:" in txt[i] or x == lm.tok.eos_token_id
        if all(done):
            break
        att = torch.cat([att, torch.ones_like(att[:, :1])], 1)
        cur, pos, mask = nxt[:, None], pos[:, -1:] + 1, att[:, None, None, :]
    return txt
