"""Figures for README/slides, drawn only from results/*.json."""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import common

INK, MUTE, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE, AQUA, YELLOW, GRAY = "#257de0", "#f47230", "#00b894", "#f2a600", "#9a9a9a"
MODELS = [("ouro1.4b", "Ouro-1.4B (T=4)"), ("ouro2.6b", "Ouro-2.6B (T=4)"), ("rllama1.4b", "R-Llama-1.4B (T=32)"), ("huginn3.5b", "Huginn-3.5B (T=32)"), ("loopedmoe8.8b", "LoopedMoE-8.8B (T=8)")]
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": MUTE,
                     "xtick.color": MUTE, "ytick.color": MUTE, "text.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .7,
                     "axes.axisbelow": True, "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "legend.frameon": False, "lines.linewidth": 2, "figure.dpi": 160})
MODELS = [x for x in MODELS if (common.ROOT / "results" / x[0] / "exp1_T8.json").exists() or x[0] != "loopedmoe8.8b"]
LOOPS = {"ouro1.4b": 4, "ouro2.6b": 4, "rllama1.4b": 32, "huginn3.5b": 32, "loopedmoe8.8b": 8}
N = len(MODELS)
W = 3.25 * N
FIG = common.ROOT / "results" / "figs"
FIG.mkdir(parents=True, exist_ok=True)


def out(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)
    print("wrote", name)


def dynamics():
    fig, ax = plt.subplots(2, N, figsize=(W, 5.6))
    for j, (m, t) in enumerate(MODELS):
        r = common.load(m, f"exp1_T{LOOPS[m]}")
        x = r["loops"]
        a = ax[0, j]
        a.plot(x, r["drift"], color=BLUE, label="hidden state")
        a.plot(x[1:], np.sqrt(r["kv_alpha_delta"]["k"]), color=ORANGE, label="keys")
        a.plot(x[1:], np.sqrt(r["kv_alpha_delta"]["v"]), color=AQUA, label="values")
        a.set(title=t, ylim=(0, 1.12), xlabel="loop")
        a = ax[1, j]
        s = r["single"]
        a.bar(range(len(s)), [v["curve"][0] for v in s], color="#cfe0f5", width=.72, label="right after the loop")
        a.bar(range(len(s)), [v["curve"][-1] for v in s], color=BLUE, width=.72, label="left at the last loop")
        a.set_xticks(range(len(s)), [v["loop"] for v in s], fontsize=8 if len(s) > 8 else 10)
        a.set(xlabel="the only loop run at W4")
        a.grid(axis="x", visible=False)
    ax[0, 0].set_ylabel("change from previous loop\n(relative)")
    ax[1, 0].set_ylabel("relative state error")
    ax[0, 3].legend()
    ax[1, 0].legend(fontsize=8.5, loc="upper right")
    ax[1, 0].set_ylim(0, .55)
    out(fig, "fig1_dynamics")


def have(m, f):
    return (common.ROOT / "results" / m / f"{f}.json").exists()


def dnll(ppl, base):
    return np.log(ppl / base)


def calibration():
    """Extra NLL over BF16 for each choice of calibration loops."""
    keys = [("rtn", "no calibration (RTN)", GRAY), ("first", "loop 1 only", YELLOW), ("last", "last loop only", ORANGE),
            ("sum", "all loops, summed", "#8fbdf0"), ("bal", "all loops, equal weight", BLUE)]
    fig, ax = plt.subplots(1, 2, figsize=(W, 3.9))
    for a, b in zip(ax, (4, 3)):
        for i, (k, lab, c) in enumerate(keys):
            for j, (m, _) in enumerate(MODELS):
                if not have(m, "exp2_calibration"):
                    continue
                e = common.load(m, "exp2_calibration")["eval"]
                if f"{k}_w{b}" in e:
                    y = dnll(e[f"{k}_w{b}"]["ppl"], e["fp"]["ppl"])
                    a.bar(j + (i - 2) * .165, y, width=.15, color=c, label=lab if j == 0 else None)
        a.set_xticks(range(N), [t.replace(" (", "\n(") for _, t in MODELS])
        a.set(title=f"W{b}: NLL added by quantization (lower is better)", ylabel="ΔNLL vs BF16")
        a.grid(axis="x", visible=False)
    ax[0].legend(ncols=2, fontsize=9)
    out(fig, "fig2_calibration")


def schedule():
    fig, ax = plt.subplots(1, N, figsize=(W, 3.6))
    for a, (m, t) in zip(ax, MODELS):
        a.set_title(t)
        if not have(m, "exp3_schedule_rtn_w4"):
            continue
        r = common.load(m, "exp3_schedule_rtn_w4")
        T = r["T"]
        f = lambda keep: sorted((x["read_bits"], x["dnll"][0]) for x in r["rows"] if keep(x))
        h = lambda x: x["hi"] or []
        late = f(lambda x: x["kind"] != "uniform" and h(x) == list(range(T - len(h(x)) + 1, T + 1)))
        early = f(lambda x: x["kind"] != "uniform" and h(x) == list(range(1, len(h(x)) + 1)))
        uni = f(lambda x: x["kind"] == "uniform") + [late[0]]
        for pts, c, lab, mk in ((early, YELLOW, "extra bits in the first loops", "o"), (late, BLUE, "extra bits in the last loops", "o"),
                                (sorted(uni), GRAY, "same bits in every loop", "s")):
            a.plot(*zip(*pts), color=c, marker=mk, ms=5, label=lab)
        a.set(xlabel="weight bits read per loop (average)")
        a.set_ylim(bottom=-.003)
    ax[0].set_ylabel("ΔNLL vs BF16")
    ax[0].legend(fontsize=8.5)
    out(fig, "fig3_schedule")


def cache():
    fig, ax = plt.subplots(1, N, figsize=(W, 3.6))
    for a, (m, t) in zip(ax, MODELS):
        a.set_title(t)
        if not have(m, "exp4_kv"):
            continue
        r = common.load(m, "exp4_kv")
        for k, c, lab, mk in (("direct", GRAY, "quantize each loop alone", "s"), ("reuse", YELLOW, "stop updating after loop k", "^"),
                              ("delta", BLUE, "quantize the change", "o")):
            pts = sorted((x["avg_bits"], max(x["dnll"][0], 1e-3)) for x in r["rows"] if x["kind"] == k)
            if pts:
                a.plot(*zip(*pts), color=c, marker=mk, ms=5, lw=0 if k == "delta" else 1.5, label=lab)
        a.set_yscale("log")
        a.set(xlabel="KV cache bits per value", ylim=(8e-4, 6))
    ax[0].set_ylabel("ΔNLL vs BF16 (log, floor 0.001)")
    ax[0].legend(fontsize=8.5, loc="lower left")
    out(fig, "fig4_cache")


def transfer():
    """Rows: where the GPTQ samples came from. Columns: the loop where the output error is measured."""
    ms = [x for x in MODELS if have(x[0], "exp6_transfer")]
    fig, ax = plt.subplots(1, len(ms), figsize=(3.25 * len(ms), 3.3))
    for a, (m, t) in zip(ax, ms):
        r = common.load(m, "exp6_transfer")
        L = [str(x) for x in r["loops"]]
        own = np.array([[s["err"][l][i] for i, l in enumerate(L)] for s in r["sites"]])
        rows = ["rtn", *L, "bal"]
        M = np.array([np.median(np.array([s["err"][k] for s in r["sites"]]) / own, 0) for k in rows])
        a.imshow(M, cmap="Blues", vmin=.9, vmax=2.2, aspect="auto")
        for i in range(len(rows)):
            for j in range(len(L)):
                a.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=8 if len(L) > 4 else 9.5, color="white" if M[i, j] > 1.7 else INK)
        a.set_xticks(range(len(L)), L)
        a.set_yticks(range(len(rows)), ["plain", *[f"loop {l}" for l in L], "all loops"])
        a.grid(False)
        a.spines[:].set_visible(False)
        a.set(title=t, xlabel="error measured in loop")
    ax[0].set_ylabel("calibrated on")
    out(fig, "fig5_transfer")


TRAJ = [("W4 plain", GRAY), ("W4 calibrated", "#8fbdf0"), ("3-bit cache, each loop alone", YELLOW), ("difference cache", AQUA), ("W4 plain + 3-bit cache", ORANGE), ("full method", BLUE)]


def trajectory():
    ms = [x for x in MODELS if have(x[0], "exp6_traj")]
    fig, ax = plt.subplots(1, len(ms), figsize=(3.25 * len(ms), 3.6))
    for a, (m, t) in zip(ax, ms):
        r = {x["config"]: x for x in common.load(m, "exp6_traj")["rows"]}
        for k, c in TRAJ:
            a.plot(range(1, LOOPS[m] + 1), r[k]["err"], color=c, label=k, marker="o" if LOOPS[m] < 9 else None, ms=4)
        a.set(title=t, xlabel="loop")
        a.set_ylim(bottom=0)
        a.grid(axis="x", visible=False)
    ax[0].set_ylabel("relative error of the hidden state")
    fig.legend(*ax[0].get_legend_handles_labels(), ncols=6, fontsize=9, loc="lower center", bbox_to_anchor=(.5, -.07))
    fig.tight_layout()
    fig.savefig(FIG / "fig6_trajectory.png", bbox_inches="tight")
    plt.close(fig)
    print("wrote fig6_trajectory")


def cache_parts():
    """Why the difference cache works: closed loop, keys against values, and which loop must not be coarse."""
    ms = [x for x in MODELS if have(x[0], "exp6_cache")]
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.7), width_ratios=[1, 1, 1.2])
    R = {m: common.load(m, "exp6_cache")["rows"] for m, _ in ms}
    fl = lambda v: max(v, 1e-3)
    names = [t.split(" (")[0] for _, t in ms]
    for i, (how, c) in enumerate((("open", GRAY), ("=1", "#8fbdf0"), ("fitted", BLUE))):
        ys = [fl(next(r["dnll"][0] for r in R[m] if r["what"] == "design" and r["name"] == "chosen" and how in r["how"].replace("alpha = 1", "=1").replace("alpha 1", "=1").replace(" = ", "=") and ("closed" in r["how"]) == (how != "open"))) for m, _ in ms]
        ax[0].bar(np.arange(len(ms)) + (i - 1) * .27, ys, .25, color=c, label=["open loop: predict from the original", "closed loop, α = 1", "closed loop, fitted α"][i])
    ax[0].set(title="How to predict", yscale="log", ylabel="ΔNLL (log, floor 0.001)", ylim=(8e-4, 3))
    ax[0].set_xticks(range(len(ms)), names, fontsize=8)
    for i, (w, d, c, lab) in enumerate((("k", 0, GRAY, "keys alone"), ("k", 1, BLUE, "keys, difference"), ("v", 0, "#cfcfcf", "values alone"), ("v", 1, "#8fbdf0", "values, difference"))):
        ys = [fl([r["dnll"][0] for r in R[m] if r["what"] == "which" and r["name"] == w][d]) for m, _ in ms]
        ax[1].bar(np.arange(len(ms)) + (i - 1.5) * .2, ys, .18, color=c, label=lab)
    ax[1].set(title="Only keys, or only values, at 3 bits", yscale="log", ylim=(8e-4, 3))
    ax[1].set_xticks(range(len(ms)), names, fontsize=8)
    for (m, t), c in zip(ms, (BLUE, AQUA, ORANGE, YELLOW, "#7a5cc7")):
        r = [x for x in R[m] if x["what"] == "loop"]
        ax[2].plot([x["name"] / LOOPS[m] for x in r], [fl(x["dnll"][0]) for x in r], color=c, marker="o", ms=5, label=t)
    ax[2].set(title="Only one loop's cache at 2 bits", yscale="log", xlabel="position of that loop (1 = last)", ylim=(8e-4, 3))
    for a in ax:
        a.legend(fontsize=8)
        a.grid(axis="x", visible=False)
    out(fig, "fig7_cache_parts")


def loops():
    """The same model run with different loop counts."""
    ms = [x for x in MODELS if have(x[0], "exp8_loops")]
    fig, ax = plt.subplots(1, 2 * len(ms), figsize=(13, 3.6))
    for i, (m, t) in enumerate(ms):
        r = common.load(m, "exp8_loops")["rows"]
        Ts = sorted({x["T"] for x in r})
        y = lambda n: [max(next(x["dnll"][0] for x in r if x["T"] == k and x["config"] == n), 1e-3) for k in Ts]
        for a, ss in ((ax[2 * i], (("8 bits in the first quarter", YELLOW), ("5 bits in every loop", GRAY), ("8 bits in the last quarter", BLUE))),
                      (ax[2 * i + 1], (("3-bit cache, each loop alone", GRAY), ("difference cache, 3 bits", BLUE), ("difference cache, second half stores nothing", AQUA)))):
            for n, c in ss:
                a.plot(range(len(Ts)), y(n), color=c, marker="o", ms=5, label=n)
            a.set_xticks(range(len(Ts)), Ts)
            a.set(xlabel="number of loops T", yscale="log", ylim=(8e-4, 20))
            a.legend(fontsize=8, loc="upper right")
        ax[2 * i].set_title(t.split(" (")[0] + ": weights")
        ax[2 * i + 1].set_title(t.split(" (")[0] + ": cache")
    ax[0].set_ylabel("ΔNLL vs BF16 (log, floor 0.001)")
    out(fig, "fig8_loops")


def autobits():
    """Our change: hand-made against weighted bits, and where the weighted bits go."""
    ms = [x for x in MODELS if have(x[0], "exp9_bits")]
    fig, ax = plt.subplots(2, len(ms), figsize=(3.25 * len(ms), 6.4), squeeze=False)
    for j, (m, t) in enumerate(ms):
        r = common.load(m, "exp9_bits")["rows"]
        a = ax[0, j]
        for n, c, mk in (("hand-made", GRAY, "s"), ("automatic", "#8fbdf0", "o"), ("weighted, 4 layer groups", BLUE, "o")):
            p = sorted((x["avg_bits"], max(x["dnll"][0], 1e-3)) for x in r if x["name"] == n)
            a.plot(*zip(*p), color=c, marker=mk, ms=5, label={"hand-made": "hand-made pattern", "automatic": "equal weights"}.get(n, "measured weights"))
        a.set(title=t, yscale="log", xlabel="cache bits per value")
        a = ax[1, j]
        z = [x for x in r if x["name"] == "weighted, 4 layer groups"]
        z = z[len(z) // 2]
        x = range(1, LOOPS[m] + 1)
        a.step(x, z["pattern"], where="mid", color=GRAY, label="hand-made")
        a.step(x, z["mean_bits"]["k"], where="mid", color=ORANGE, label="keys, measured weights")
        a.step(x, z["mean_bits"]["v"], where="mid", color=AQUA, label="values, measured weights")
        a.set(xlabel=f"loop (budget {z['budget']:.2f} bits)", ylim=(-.2, 6.3))
    ax[0, 0].set_ylabel("ΔNLL vs BF16 (log, floor 0.001)")
    ax[1, 0].set_ylabel("bits, average over layers")
    ax[0, 0].legend(fontsize=9)
    ax[1, 0].legend(fontsize=9)
    out(fig, "fig9_autobits")


def parts():
    ms = [x for x in MODELS if have(x[0], "exp6_parts")]
    fig, ax = plt.subplots(1, len(ms), figsize=(3.25 * len(ms), 3.3))
    for a, (m, t) in zip(ax, ms):
        r = [x for x in common.load(m, "exp6_parts")["rows"] if x["what"] == "kind"]
        for i, (k, c, lab) in enumerate((("rtn", GRAY, "plain"), ("bal", BLUE, "calibrated on all loops"))):
            a.bar(np.arange(len(r)) + (i - .5) * .4, [x[k]["dnll"][0] for x in r], .37, color=c, label=lab)
        a.set_xticks(range(len(r)), [x["name"].replace("attention", "attn").replace(" ", "\n") for x in r], fontsize=8.5)
        a.set_title(t)
        a.grid(axis="x", visible=False)
    ax[0].set_ylabel("ΔNLL, only this part at W4")
    ax[0].legend(fontsize=8.5)
    out(fig, "fig10_parts")


if __name__ == "__main__":
    for f in sys.argv[1:] or ["dynamics", "calibration", "schedule", "cache", "transfer", "trajectory", "cache_parts", "loops", "autobits", "parts"]:
        globals()[f]()
