"""Calibration = WikiText-2 train. Evaluation = WikiText-2 test, LAMBADA, GSM8K test."""
from __future__ import annotations

import json

import torch

from .models import DATA


def wikitext(lm, split, seq_len, n, stride_docs=True):
    import pyarrow.parquet as pq

    text = "\n\n".join(pq.read_table(f"{DATA}/wt2_{split}.parquet", columns=["text"])["text"].to_pylist())
    ids = lm.tok(text, return_tensors="pt", add_special_tokens=False).input_ids[0]
    body = seq_len - (lm.bos is not None)
    k = ids.numel() // body
    win = ids[: k * body].view(k, body)
    if split == "train" and n:  # spread calibration windows over the whole corpus
        win = win[torch.linspace(0, k - 1, n).long()]
    elif n:
        win = win[torch.linspace(0, k - 1, min(n, k)).long()]
    if lm.bos is not None:
        win = torch.cat([torch.full((win.shape[0], 1), lm.bos), win], 1)
    return win


def lambada(lm, n):
    """List of (ids, number of target tokens). Target = the last word."""
    rows = [json.loads(l)["text"] for l in open(f"{DATA}/lambada_test.jsonl")][:n]
    out = []
    for r in rows:
        ctx, word = r.rsplit(" ", 1)
        a = lm.tok(ctx, add_special_tokens=False).input_ids
        b = lm.tok(" " + word, add_special_tokens=False).input_ids
        out.append(([lm.bos] if lm.bos is not None else []) + a + b)
        out[-1] = (out[-1], len(b))
    return out


def gsm8k(n):
    import pyarrow.parquet as pq

    t = pq.read_table(f"{DATA}/gsm8k_test.parquet")
    return list(zip(t["question"].to_pylist(), t["answer"].to_pylist()))[:n]
