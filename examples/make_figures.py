"""Draw the figures used in the README, from the library itself.
Needs the `robot` extra (PyBullet) and matplotlib (`pip install matplotlib`); takes a few minutes.
   python examples/make_figures.py            # writes docs/*.png"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import ScalarFormatter

from qloop import AerIdealBackend, AerNoisyBackend
from qloop.classical import random_sampling
from qloop.loopsim import run_episode, stream_total_time
from qloop.qaoa import (best_bitstring, make_instance, make_makespan_instance, qaoa_circuit, score_counts, tune)
from qloop.rule import recommend

OUT = sys.argv[1] if len(sys.argv) > 1 else "docs"
os.makedirs(OUT, exist_ok=True)
RED, ORANGE, BLUE, GREEN, GREY = "#c0392b", "#e08a1e", "#2b6cb0", "#2e8b57", "#bdbdbd"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", os.path.join(OUT, name))


# 1. the three integration modes -------------------------------------------------------------------------------------
def modes():
    fig, ax = plt.subplots(figsize=(9, 3.4))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.6)
    ax.axis("off")

    def bar(x, y, w, text, color, tc="white"):
        ax.add_patch(FancyBboxPatch((x, y), w, 0.62, boxstyle="round,pad=0.0,rounding_size=0.06", fc=color, ec="none"))
        ax.text(x + w / 2, y + 0.31, text, ha="center", va="center", color=tc, fontsize=9.5)

    rows = [("Blocking", 2.7), ("Asynchronous", 1.6), ("Lookahead", 0.5)]
    for label, y in rows:
        ax.text(0.0, y + 0.31, label, ha="left", va="center", fontsize=11, fontweight="bold")
    bar(2.2, 2.7, 4.2, "robots idle, waiting for the plan", RED)
    bar(6.4, 2.7, 2.6, "run plan", BLUE)
    bar(2.2, 1.6, 4.2, "greedy fallback", GREY, "#222")
    bar(6.4, 1.6, 2.6, "plan, if still useful", BLUE)
    bar(2.2, 0.5, 2.0, "task 1", GREY, "#222")
    bar(4.25, 0.5, 2.0, "task 2", BLUE)
    bar(6.3, 0.5, 2.0, "task 3", BLUE)
    ax.annotate("", xy=(4.2, 1.35), xytext=(2.2, 1.35), arrowprops=dict(arrowstyle="->", color=ORANGE, lw=2))
    ax.text(2.2, 1.45, "request for task 2 sent while task 1 runs", color=ORANGE, fontsize=8.5, va="bottom")
    ax.annotate("", xy=(9.6, 0.15), xytext=(2.2, 0.15), arrowprops=dict(arrowstyle="->", color="#222", lw=1.5))
    ax.text(9.6, 0.0, "time", ha="right", va="top", fontsize=9)
    save(fig, "modes.png")


# 2. the decision rule -------------------------------------------------------------------------------------------------
def rule_map():
    ratios = np.logspace(-1.5, 1.2, 400)
    modes_order = ["block", "async", "async_lookahead", "skip"]
    cmap = ListedColormap([GREEN, "#7fb2e5", BLUE, RED])
    fig, axes = plt.subplots(2, 1, figsize=(8, 2.6), sharex=True)
    for ax, queue in zip(axes, ("parallel", "serial")):
        row = [[modes_order.index(recommend(r, 1.0, queue).mode) for r in ratios]]
        ax.imshow(row, aspect="auto", cmap=cmap, vmin=0, vmax=3,
                  extent=[np.log10(ratios[0]), np.log10(ratios[-1]), 0, 1])
        ax.set_yticks([])
        ax.set_ylabel(f"{queue}\nqueue", rotation=0, ha="right", va="center")
        for s in ax.spines.values():
            s.set_visible(False)
    ticks = [0.05, 0.15, 0.5, 1, 2, 5, 10]
    axes[1].set_xticks(np.log10(ticks))
    axes[1].set_xticklabels([f"{t:g}" for t in ticks])
    axes[1].set_xlabel("latency / batch duration (L / T)")
    handles = [plt.Rectangle((0, 0), 1, 1, fc=c) for c in (GREEN, "#7fb2e5", BLUE, RED)]
    fig.legend(handles, ["block", "async + fallback", "async + lookahead (depth ceil(L/T))", "skip the call"],
               ncol=4, loc="upper center", frameon=False, fontsize=8, bbox_to_anchor=(0.55, 1.08))
    save(fig, "decision_rule.png")


# 3. QAOA against noise --------------------------------------------------------------------------------------------------
def noise():
    sizes, scales, shots, reps = (10, 12, 14), (0.5, 1.0, 2.0, 4.0), 128, 8
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    colors = {10: BLUE, 12: ORANGE, 14: "#7b3fa0"}
    for n in sizes:
        insts = [make_instance(n, seed=s) for s in range(reps)]
        circs = []
        for k, inst in enumerate(insts):
            g, b, _ = tune(inst, 2, seed=k)
            circs.append(qaoa_circuit(inst, g, b))
        ys = []
        for backend in [AerIdealBackend()] + [AerNoisyBackend(sc) for sc in scales]:
            ys.append(np.mean([score_counts(i, backend.run(c, shots, seed=k).counts)["ar_best"]
                               for k, (i, c) in enumerate(zip(insts, circs))]))
        ax.plot(range(len(ys)), ys, "-o", color=colors[n], lw=2, label=f"{n} waypoints")
        ax.axhline(np.mean([random_sampling(i, shots, k) for k, i in enumerate(insts)]), color=colors[n], ls=":", lw=1)
    ax.set_xticks(range(len(scales) + 1))
    ax.set_xticklabels(["ideal"] + [f"x{sc:g}" for sc in scales])
    ax.set_xlabel("noise scale of the simulated device")
    ax.set_ylabel(f"best of {shots} shots, approximation ratio")
    ax.set_title("QAOA loses its edge as noise grows", fontsize=11)
    ax.text(0.99, 0.02, "dotted: random sampling, same shots", transform=ax.transAxes, ha="right", fontsize=8, color="#555")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    save(fig, "qaoa_vs_noise.png")


# 4. latency in the loop ---------------------------------------------------------------------------------------------------
def latency():
    N, BATCHES, SHOTS, RATE = 8, 8, 128, 50
    backend = AerNoisyBackend(1.0)
    insts = [make_makespan_instance(N, seed=500 + k) for k in range(BATCHES)]
    pts, plans = [i.pts for i in insts], []
    for k, inst in enumerate(insts):
        g, b, _ = tune(inst, 2, seed=k)
        plans.append(int(best_bitstring(inst, backend.run(qaoa_circuit(inst, g, b), SHOTS, seed=k).counts), 2))
    greedy = sum(run_episode(p, None, 0.0, "none", RATE)["makespan"] for p in pts)
    T = greedy / BATCHES
    lat = [0.2, 0.5, 1, 2, 3, 5, 8, 12]

    def curve(lookahead, mode, serial=False):
        return [stream_total_time(pts, plans, L, lookahead, mode, RATE, serial_queue=serial) / greedy for L in lat]

    series = [("blocking", curve(1, "sync"), RED, "-", "o"),
              ("asynchronous, no lookahead", curve(1, "async"), ORANGE, "-", "s"),
              ("asynchronous, lookahead 3, parallel queue", curve(3, "async"), BLUE, "-", "^"),
              ("asynchronous, lookahead 3, serial queue", curve(3, "async", True), BLUE, "--", "v")]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for label, y, color, ls, marker in series:
        ax.plot(lat, y, color=color, ls=ls, marker=marker, lw=2, ms=6, label=label)
    ax.axhline(1.0, color="#555", lw=1)
    ax.text(lat[0], 1.0, "greedy only ", va="bottom", ha="center", fontsize=8, color="#555")
    ax.set_xscale("log")
    ax.set_xticks(lat)
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.set_xlabel(f"planner latency L (s); batch duration T is about {T:.1f} s")
    ax.set_ylabel("total time / greedy-only")
    ax.set_title(f"What a slow planner costs a stream of {BATCHES} task batches", fontsize=11)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    save(fig, "latency_vs_total_time.png")


if __name__ == "__main__":
    modes()
    rule_map()
    noise()
    latency()
