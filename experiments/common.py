import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def args(**extra):
    p = argparse.ArgumentParser()
    p.add_argument("model")
    for k, v in extra.items():
        p.add_argument("--" + k.replace("_", "-"), type=type(v), default=v)
    return p.parse_args()


def clean(x):
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return [round(float(v), 6) for v in x]
    if isinstance(x, (np.floating, np.integer)):
        x = x.item()
    if isinstance(x, float) and not math.isfinite(x):
        return None  # e.g. the error of an expert that no token reached in this loop
    return x


def save(model, name, obj):
    d = ROOT / "results" / model
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / f".{name}.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(clean(obj), indent=1))
    tmp.replace(d / f"{name}.json")


def load(model, name):
    return json.loads((ROOT / "results" / model / f"{name}.json").read_text())


def resume(model, name):
    """Rows of an interrupted run (LOOPQUANT_RESUME=1). Lets a job give its GPU back at any time."""
    f = ROOT / "results" / model / f"{name}.json"
    return load(model, name)["rows"] if os.environ.get("LOOPQUANT_RESUME") == "1" and f.exists() else []


T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)
