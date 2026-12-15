"""Print the result tables of the README from results/*.json, so the text never drifts from the data."""
import numpy as np

import common

M = [("ouro1.4b", "Ouro-1.4B", 4), ("ouro2.6b", "Ouro-2.6B", 4), ("rllama1.4b", "R-Llama-1.4B", 32), ("huginn3.5b", "Huginn-3.5B", 32), ("loopedmoe8.8b", "LoopedMoE-8.8B", 8)]


def get(m, f):
    try:
        return common.load(m, f)
    except FileNotFoundError:
        return None


def calibration():
    ks = ["rtn", "first", "last", "sum", "skip1", "bal"]
    for b in (4, 3):
        print(f"\n| W{b} PPL | BF16 | RTN | loop 1 | last loop | all, summed | all but loop 1 | all, equal weight |\n|---|" + "---:|" * 7)
        for m, n, t in M:
            e = (get(m, "exp2_calibration") or {}).get("eval")
            if not e:
                continue
            v = {k: e[f"{k}_w{b}"]["ppl"] for k in ks if f"{k}_w{b}" in e}
            if not v:
                continue
            best = min(v.values())
            print(f"| {n} | {e['fp']['ppl']:.2f} | " + " | ".join((f"**{v[k]:.2f}**" if v[k] == best else f"{v[k]:.2f}") if k in v else "–" for k in ks) + " |")


def schedule():
    print("\n| ΔNLL, 5 bits read per loop | first quarter gets 8 b | every loop 5 b | last quarter gets 8 b | (all 4 b) |\n|---|---:|---:|---:|---:|")
    for m, n, t in M:
        r = get(m, "exp3_schedule_rtn_w4")
        if not r:
            continue
        q = t // 4
        f = lambda hi: next((f"{x['dnll'][0]:+.4f}" for x in r["rows"] if x["kind"] != "uniform" and x["hi"] == hi), "–")
        u = next((f"{x['dnll'][0]:+.4f}" for x in r["rows"] if x["kind"] == "uniform" and x["read_bits"] == 5), "–")
        print(f"| {n} (T={t}) | {f(list(range(1, q + 1)))} | {u} | {f(list(range(t - q + 1, t + 1)))} | {f([])} |")


def cache():
    for m, n, t in M:
        r = get(m, "exp4_kv")
        if not r:
            continue
        print(f"\n{n} (T={t}), BF16 PPL {r['fp']['ppl']:.2f}, LAMBADA {np.mean(r['fp']['lambada']):.3f}\n\n| cache | bits per loop | average bits | ΔNLL | LAMBADA |\n|---|---|---:|---:|---:|")
        for x in r["rows"]:
            b = x["bits"]
            runs = []
            for v in b:
                if runs and runs[-1][0] == v:
                    runs[-1][1] += 1
                else:
                    runs.append([v, 1])
            s = ", ".join(f"{v}×{c}" if c > 1 else str(v) for v, c in runs) if t > 6 else ", ".join(map(str, b))
            print(f"| {x['kind']} | {s} | {x['avg_bits']:.2f} | {x['dnll'][0]:+.4f} | {x['lambada']:.3f} |")


def combined():
    print("\n| | config | PPL | ΔNLL [95% CI] | LAMBADA | cache bits |\n|---|---|---:|---:|---:|---:|")
    for m, n, t in M:
        r = get(m, "exp5_combined")
        for x in r["rows"] if r else []:
            d = x["dnll"]
            print(f"| {n} | {x['config']} | {x['ppl']:.2f} | {d[0]:+.4f} [{d[1]:+.4f}, {d[2]:+.4f}] | {x['lambada']:.3f} | {x['kv_avg_bits']:.2f} |")
    print("\n| GSM8K | config | correct | accuracy | paired difference to BF16 [95% CI] |\n|---|---|---:|---:|---:|")
    for m, n, t in M:
        r = get(m, "exp5_gsm8k")
        b = np.array(r["rows"][0]["hits"]) if r else None
        for x in r["rows"] if r else []:
            h = np.array(x["hits"])
            k = min(len(h), len(b))
            d = h[:k] - b[:k]
            bs = np.random.default_rng(0).choice(d, (5000, k)).mean(1)
            print(f"| {n} | {x['config']} | {int(h.sum())}/{len(h)} | {100 * h.mean():.1f}% | {100 * d.mean():+.1f} [{100 * np.quantile(bs, .025):+.1f}, {100 * np.quantile(bs, .975):+.1f}] pt |")


NM = {"hand-made": "hand-made", "automatic": "equal weights", "weighted, 4 layer groups": "measured weights"}


def autobits():
    print("\n| cache bits | hand-made, ΔNLL | equal weights | measured weights | measured − hand-made [95% CI] | LAMBADA, hand-made → measured | best on training text |\n|---|---:|---:|---:|---:|---:|---|")
    for m, n, t in M:
        r = get(m, "exp9_bits")
        P = (get(m, "exp9_bits_pick3") or {"rows": []})["rows"]
        for x in r["rows"] if r else []:
            if x["name"] == "hand-made":
                c = {z["name"]: z["dnll"][0] for z in P if z["pattern"] == x["pattern"] and z["name"] in NM}
                y, w = (next((z for z in r["rows"] if z["name"] == k and z["pattern"] == x["pattern"]), None) for k in ("automatic", "weighted, 4 layer groups"))
                if w:
                    d = w["vs_hand"]
                    print(f"| {n}, {x['budget']:.2f} | {x['dnll'][0]:+.4f} | {y['dnll'][0]:+.4f} | {w['dnll'][0]:+.4f} | {d[0]:+.4f} [{d[1]:+.4f}, {d[2]:+.4f}] | {x['lambada']:.3f} → {w['lambada']:.3f} | {NM[min(c, key=c.get)] if len(c) == 3 else '–'} |")


def gradient():
    r = get("ouro1.4b", "exp9_bits_pick")
    P = ["hand-made", "automatic", "automatic, power 0.25", "automatic, power 0.5", "automatic, power 1"]
    print("\n| cache bits (Ouro-1.4B, training text) | " + " | ".join(P) + " |\n|---|" + "---:|" * 5)
    for b in sorted({x["budget"] for x in r["rows"]}, reverse=True):
        print(f"| {b:.2f} | " + " | ".join(f"{next(x['dnll'][0] for x in r['rows'] if x['name'] == p and x['budget'] == b):+.4f}" for p in P) + " |")
    print("\n| calibration | equal loop weights, ΔNLL | gradient weights, ΔNLL | difference [95% CI] | LAMBADA |\n|---|---:|---:|---:|---:|")
    for m, n, t in M:
        e = (get(m, "exp7_weighted") or {"eval": {}})["eval"].get("test", {})
        for b in (4, 3):
            if f"gradtok_w{b}" in e:
                x, y = e[f"bal_w{b}"], e[f"gradtok_w{b}"]
                d = y["vs_bal"]
                print(f"| {n}, W{b} | {x['dnll'][0]:+.4f} | {y['dnll'][0]:+.4f} | {d[0]:+.4f} [{d[1]:+.4f}, {d[2]:+.4f}] | {np.mean(x['lambada']):.3f} → {np.mean(y['lambada']):.3f} |")


def analysis():
    cf = []
    R = {m: get(m, "exp6_drop") for m, _, _ in M}
    for r in R.values():
        cf += [x["config"] for x in r["rows"] if x["config"] not in cf] if r else []
    ms = [x for x in M if R[x[0]]]
    print("\n| ΔNLL vs BF16 | " + " | ".join(n for _, n, _ in ms) + " |\n|---|" + "---:|" * len(ms))
    for c in cf:
        v = [next((x["dnll"][0] for x in R[m]["rows"] if x["config"] == c), None) for m, _, _ in ms]
        print(f"| {c} | " + " | ".join("–" if x is None else f"{x:+.4f}" for x in v) + " |")
    for m, n, _ in M:
        r = get(m, "exp8_loops")
        if r:
            Ts = sorted({x["T"] for x in r["rows"]})
            print(f"\n| {n}, ΔNLL | " + " | ".join(f"T={t}" for t in Ts) + " |\n|---|" + "---:|" * len(Ts))
            for c in dict.fromkeys(x["config"] for x in r["rows"] if x["config"] != "BF16"):
                print(f"| {c} | " + " | ".join(f"{next(x['dnll'][0] for x in r['rows'] if x['T'] == t and x['config'] == c):+.4f}" for t in Ts) + " |")


if __name__ == "__main__":
    calibration(), schedule(), cache(), combined(), autobits(), gradient(), analysis()
