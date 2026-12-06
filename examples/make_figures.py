"""Draw the figures used in the README, from the library itself.
Needs the `robot` and `viz` extras (PyBullet and matplotlib); takes several minutes.
   python examples/make_figures.py [outdir]            # writes docs/*.png and docs/*.gif"""
import os
import sys
from functools import lru_cache

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.ticker import ScalarFormatter

from qloop import AerIdealBackend, AerNoisyBackend
from qloop.bloch import bloch_from_counts, exact_bloch, tomography_circuits
from qloop.classical import random_sampling
from qloop.loopsim import run_episode, stream_total_time
from qloop.model import estimate_alpha, stream_ratio
from qloop.qaoa import (best_by_true_cost, best_bitstring, make_instance, make_makespan_instance, qaoa_circuit, score_counts, tune)
from qloop.replay import replay
from qloop.rule import recommend
from qloop import three_robot
from qloop.viz import record_episode, save_frames, save_gif

OUT = sys.argv[1] if len(sys.argv) > 1 else "docs"
os.makedirs(OUT, exist_ok=True)
RED, ORANGE, BLUE, GREEN, GREY = "#c0392b", "#e08a1e", "#2b6cb0", "#2e8b57", "#bdbdbd"
RC = ["#1b6ca8", "#d95f02", "#2e8b57"]
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
NL = chr(10)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", os.path.join(OUT, name), flush=True)


def box(ax, x, y, w, h, text, fc, tc="white", fs=9.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.0,rounding_size=0.08", fc=fc, ec="none"))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=tc, fontsize=fs, fontweight="bold" if bold else None)


def arrow(ax, a, b, color="#555", style="-|>"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=12, color=color, lw=1.4))


# 1. the three integration modes -------------------------------------------------------------------------------------
def modes():
    fig, ax = plt.subplots(figsize=(9, 3.4))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.6)
    ax.axis("off")
    for label, y in (("Blocking", 2.7), ("Asynchronous", 1.6), ("Lookahead", 0.5)):
        ax.text(0.0, y + 0.31, label, ha="left", va="center", fontsize=11, fontweight="bold")
    box(ax, 2.2, 2.7, 4.2, 0.62, "robots idle, waiting for the plan", RED)
    box(ax, 6.4, 2.7, 2.6, 0.62, "run plan", BLUE)
    box(ax, 2.2, 1.6, 4.2, 0.62, "greedy fallback", GREY, "#222")
    box(ax, 6.4, 1.6, 2.6, 0.62, "plan, if still useful", BLUE)
    box(ax, 2.2, 0.5, 2.0, 0.62, "task 1", GREY, "#222")
    box(ax, 4.25, 0.5, 2.0, 0.62, "task 2", BLUE)
    box(ax, 6.3, 0.5, 2.0, 0.62, "task 3", BLUE)
    arrow(ax, (2.2, 1.35), (4.2, 1.35), ORANGE)
    ax.text(2.2, 1.45, "request for task 2 sent while task 1 runs", color=ORANGE, fontsize=8.5, va="bottom")
    arrow(ax, (2.2, 0.15), (9.6, 0.15), "#222")
    ax.text(9.6, 0.0, "time", ha="right", va="top", fontsize=9)
    save(fig, "modes.png")


# 2. how the pieces fit together ---------------------------------------------------------------------------------------
def architecture():
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 4.6)
    ax.axis("off")
    box(ax, 0.1, 1.9, 1.9, 0.9, "planner" + NL + "QAOA or classical", "#7b3fa0", fs=8.5)
    ax.text(3.3, 4.35, "one backend interface", ha="center", fontsize=10, fontweight="bold")
    for i, t in enumerate(("ideal simulator", "noisy simulator", "offline device model", "IBM Quantum hardware")):
        box(ax, 2.35, 3.55 - i * 0.72, 1.95, 0.58, t, BLUE if i < 3 else RED, fs=8)
    box(ax, 4.65, 1.7, 1.45, 1.3, NL.join(["LatencyInjector", "modelled or", "slept delay"]), ORANGE, fs=8.5)
    box(ax, 6.5, 1.2, 1.9, 2.3, NL.join(["control loop", "PyBullet", "", "blocking", "asynchronous", "lookahead"]), GREEN, fs=9)
    box(ax, 8.9, 3.0, 1.4, 0.8, "viz" + NL + "GIF, frames", "#555", fs=8.5)
    box(ax, 8.9, 1.95, 1.4, 0.8, "model" + NL + "replay", "#555", fs=8.5)
    box(ax, 8.9, 0.9, 1.4, 0.8, "measure" + NL + "rule", "#555", fs=8.5)
    box(ax, 6.5, 0.15, 1.9, 0.65, "LivePlanner (thread)", "#8a8a8a", fs=8.5)
    arrow(ax, (2.0, 2.35), (2.35, 2.35))
    arrow(ax, (4.3, 2.35), (4.65, 2.35))
    arrow(ax, (6.1, 2.35), (6.5, 2.35))
    arrow(ax, (8.4, 3.1), (8.9, 3.4))
    arrow(ax, (8.4, 2.35), (8.9, 2.35))
    arrow(ax, (8.9, 1.3), (8.4, 1.7))
    arrow(ax, (7.45, 0.8), (7.45, 1.2))
    ax.text(3.3, 0.3, "ledger: a hard QPU-time budget" + NL + "for every real-hardware job", ha="center", va="center", fontsize=8.5, color=RED)
    save(fig, "architecture.png")


# 3. the decision rule -------------------------------------------------------------------------------------------------
def rule_map():
    ratios = np.logspace(-1.5, 1.2, 400)
    modes_order = ["block", "async", "async_lookahead", "skip"]
    cmap = ListedColormap([GREEN, "#7fb2e5", BLUE, RED])
    fig, axes = plt.subplots(2, 1, figsize=(8, 2.6), sharex=True)
    for ax, queue in zip(axes, ("parallel", "serial")):
        row = [[modes_order.index(recommend(r, 1.0, queue).mode) for r in ratios]]
        ax.imshow(row, aspect="auto", cmap=cmap, vmin=0, vmax=3, extent=[np.log10(ratios[0]), np.log10(ratios[-1]), 0, 1])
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


# 4. QAOA against noise --------------------------------------------------------------------------------------------------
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


# shared stream of tasks for the latency, model and replay figures ------------------------------------------------------------
@lru_cache(maxsize=1)
def stream_setup():
    N, BATCHES, SHOTS, RATE = 8, 8, 128, 50
    backend = AerNoisyBackend(1.0)
    insts = [make_makespan_instance(N, seed=500 + k) for k in range(BATCHES)]
    pts, plans = [i.pts for i in insts], []
    for k, inst in enumerate(insts):
        g, b, _ = tune(inst, 2, seed=k)
        plans.append(int(best_bitstring(inst, backend.run(qaoa_circuit(inst, g, b), SHOTS, seed=k).counts), 2))
    greedy = sum(run_episode(p, None, 0.0, "none", RATE)["makespan"] for p in pts)
    return pts, plans, greedy, greedy / BATCHES, RATE


def latency():
    pts, plans, greedy, T, RATE = stream_setup()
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
    ax.set_title("What a slow planner costs a stream of 8 task batches", fontsize=11)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    save(fig, "latency_vs_total_time.png")


# 5. the instant model against the simulated loop ---------------------------------------------------------------------------------
def model_vs_loop():
    pts, plans, greedy, T, RATE = stream_setup()
    alpha = estimate_alpha(pts, plans, RATE)
    lat = np.array([0.5, 1, 2, 3, 4, 6, 8, 10, 12, 16])
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for D, color, marker in ((1, ORANGE, "s"), (3, BLUE, "^")):
        sim = [stream_total_time(pts, plans, L, D, "async", RATE) / greedy for L in lat]
        ax.plot(lat, sim, marker, color=color, ms=7, label=f"simulated loop, lookahead {D}")
        xs = np.linspace(lat[0], lat[-1], 200)
        ax.plot(xs, [stream_ratio(x, T, D, 8, "async", False, alpha) for x in xs], "-", color=color, lw=1.6,
                label=f"model, lookahead {D}")
    ax.axhline(1.0, color="#555", lw=1)
    errs = [abs(stream_total_time(pts, plans, L, D, "async", RATE) / greedy - stream_ratio(L, T, D, 8, "async", False, alpha))
            for L in lat for D in (1, 3)]
    print(f"model vs loop: mean abs error {np.mean(errs):.3f}, max {np.max(errs):.3f} over {len(errs)} points", flush=True)
    ax.set_xlabel(f"planner latency L (s); T = {T:.1f} s, measured plan gain alpha = {alpha:.3f}")
    ax.set_ylabel("total time / greedy-only (asynchronous)")
    ax.set_title("The instant model against the simulated loop", fontsize=11)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    save(fig, "model_vs_loop.png")


# 6. replay with variable latencies ---------------------------------------------------------------------------------------------------
def replay_fig():
    pts, plans, greedy, T, RATE = stream_setup()
    samples = list(np.random.default_rng(3).lognormal(np.log(8.0), 0.35, 30))     # an example set of 30 measured round trips
    res = replay(pts, plans, samples, lookahead=3, mode="async", rate_hz=RATE, draws=40, seed=1)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.6), gridspec_kw={"width_ratios": [1, 1.3]})
    a1.hist(samples, bins=10, color=BLUE, alpha=0.85)
    a1.axvline(np.median(samples), color="#222", lw=1.2)
    a1.set_xlabel("measured round trip (s)")
    a1.set_ylabel("calls")
    a1.set_title("30 example latency samples", fontsize=10)
    srcs = ["constant", "empirical", "lognormal"]
    a2.boxplot([res[s]["ratios"] for s in srcs], tick_labels=["constant\n(median)", "resampled", "lognormal fit"], widths=0.5,
               boxprops=dict(color=BLUE), medianprops=dict(color=RED))
    a2.axhline(1.0, color="#555", lw=1)
    a2.set_ylabel("total time / greedy-only")
    a2.set_title("Stream of 8 batches, asynchronous, lookahead 3", fontsize=10)
    fig.tight_layout()
    save(fig, "replay.png")


# 7. noise shrinks the Bloch vectors ------------------------------------------------------------------------------------------------------
def bloch():
    inst = make_instance(8, seed=2)
    g, b, _ = tune(inst, 2, seed=0)
    qc = qaoa_circuit(inst, g, b)
    exact = np.linalg.norm(exact_bloch(qc), axis=1)
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    w = 0.2
    series = [("exact", exact, "#555")]
    for name, be, color in (("ideal simulator", AerIdealBackend(), BLUE), ("noisy x1", AerNoisyBackend(1.0), ORANGE),
                            ("noisy x4", AerNoisyBackend(4.0), RED)):
        counts = [be.run(c, 20000, seed=3).counts for c in tomography_circuits(qc)]
        series.append((name, np.linalg.norm(bloch_from_counts(counts, 8), axis=1), color))
    for k, (name, v, color) in enumerate(series):
        ax.bar(np.arange(8) + (k - 1.5) * w, v, w, label=name, color=color)
    ax.set_xlabel("qubit")
    ax.set_ylabel("length of the Bloch vector")
    ax.set_title("Noise shrinks each qubit's Bloch vector (QAOA circuit, 8 qubits)", fontsize=10)
    ax.legend(frameon=False, fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    save(fig, "bloch.png")


# 8. three robots -----------------------------------------------------------------------------------------------------------------------------
def three_robots():
    inst = three_robot.make_instance(7, seed=4)
    g, b = three_robot.tune(inst, 2, seed=0)
    counts = AerIdealBackend().run(three_robot.qaoa_circuit(inst, g, b), 256, seed=0).counts
    x = three_robot.score_counts(inst, counts)["best"]
    robot = three_robot.decode(x, inst.m)
    fig, ax = plt.subplots(figsize=(4.6, 4.6))
    for k in range(3):
        mine = inst.pts[robot == k]
        pos, rem, path = three_robot.STARTS[k], list(range(len(mine))), [three_robot.STARTS[k]]
        while rem:
            j = rem[int(np.argmin(np.linalg.norm(mine[rem] - pos, axis=1)))]
            pos = mine[j]
            path.append(pos)
            rem.remove(j)
        path = np.array(path)
        ax.plot(path[:, 0], path[:, 1], "-", color=RC[k], lw=1.8)
        ax.scatter(mine[:, 0], mine[:, 1], s=80, color=RC[k], zorder=3)
        ax.scatter([three_robot.STARTS[k][0]], [three_robot.STARTS[k][1]], marker="s", s=110, color=RC[k], ec="black", zorder=4)
    ax.set_xlim(-0.08, 1.08)
    ax.set_ylim(-0.08, 1.08)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("Three robots: a QAOA plan, 7 waypoints (squares: starts)", fontsize=9)
    save(fig, "three_robots.png")


# 9. episodes: asynchronous and blocking from the same plan ----------------------------------------------------------------------------
def episodes():
    inst = make_makespan_instance(10, seed=788)
    g, b, _ = tune(inst, 2, seed=11)
    plan = best_by_true_cost(inst, AerNoisyBackend(1.0).run(qaoa_circuit(inst, g, b), 128, seed=1).counts)
    a = record_episode(inst.pts, plan, latency_s=1.0, mode="async")
    s = record_episode(inst.pts, plan, latency_s=8.0, mode="sync")
    save_gif(a, os.path.join(OUT, "episode.gif"))
    save_gif(s, os.path.join(OUT, "episode_blocking.gif"))
    save_frames(a, os.path.join(OUT, "episode_frames.png"))
    print(f"async makespan {a.makespan:.2f} s; blocking (8 s latency) {s.makespan:.2f} s", flush=True)


if __name__ == "__main__":
    for fn in (modes, architecture, rule_map, noise, latency, model_vs_loop, replay_fig, bloch, three_robots, episodes):
        fn()
