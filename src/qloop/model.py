"""A scheduling model of a stream of tasks with a slow planner, with no robot dynamics, so it is instant to evaluate.

A stream has N batches. Each lasts T seconds under the greedy fallback and (1 - alpha) T seconds when the plan is available from
the start (alpha is the plan's gain, a property of your planner and fallback; `estimate_alpha` measures it in the loop).
Batch k is announced `D` batches ahead, so its request is sent when batch k - D starts (at t = 0 for k < D) and the plan is
ready L seconds later (parallel queue) or after the previous request has finished (serial queue). With w the time the plan is
still missing when batch k starts:

    blocking ("sync"):  the batch stalls for w, then runs with the plan:           d = w + (1 - alpha) T
    asynchronous:       greedy until the plan arrives, then the plan (linear gain): d = T (1 - alpha max(0, 1 - w / T))

Closed-form consequences (steady state, parallel queue): the asynchronous plan gives its full gain for L <= D (1 - alpha) T
(roughly L <= D T) and none at L = (D + 1) T; a single blocking call costs (1 - alpha) + L / T of the greedy time; with a serial
queue and L > T the lag grows by L - T per batch, so an asynchronous plan never arrives in time.

The model was checked against the simulated loop for one planner family; treat it as a fast approximation, and verify it on your
own system with `estimate_alpha` and `qloop.loopsim.stream_total_time`.
"""
import numpy as np


def _latency(L, k):
    return float(L[k]) if hasattr(L, "__len__") else float(L)


def stream_ratio(L, T, D, N, mode="async", serial=False, alpha=0.07) -> float:
    """Total time of the stream divided by the greedy-only total time. `L` is one latency, or one per request."""
    if mode not in ("sync", "async"):
        raise ValueError("mode must be 'sync' or 'async'")
    if T <= 0 or N < 1 or D < 0 or not 0 <= alpha < 1:
        raise ValueError("need T > 0, N >= 1, D >= 0 and 0 <= alpha < 1")
    t, ready_prev, starts = 0.0, 0.0, []
    for k in range(N):
        starts.append(t)
        req = 0.0 if k < D else starts[k - D]          # D = 0: the request is sent when the batch itself starts
        base = max(req, ready_prev) if serial else req
        ready = base + _latency(L, k)
        ready_prev = ready
        w = max(0.0, ready - t)
        t += w + (1 - alpha) * T if mode == "sync" else T * (1 - alpha * max(0.0, 1 - w / T))
    return t / (N * T)


def fit_alpha(rows, N, mode="async", serial=False, grid=None) -> float:
    """Least-squares alpha for measured (L, T, D, ratio) rows, by a grid search over alpha in [0, 0.3]."""
    grid = np.linspace(0.0, 0.3, 301) if grid is None else grid
    errs = [sum((stream_ratio(L, T, D, N, mode, serial, a) - r) ** 2 for L, T, D, r in rows) for a in grid]
    return float(grid[int(np.argmin(errs))])


def block_threshold(alpha, tolerance=0.10) -> float:
    """Latency, as a fraction of T, at which a single blocking call makes the batch `tolerance` slower than greedy-only:
    (1 - alpha) + L / T = 1 + tolerance, so L / T = tolerance + alpha."""
    return tolerance + alpha


def full_gain_latency(T, D, alpha) -> float:
    """Largest latency for which an asynchronous plan with lookahead D still gives its full gain: D (1 - alpha) T."""
    return D * (1 - alpha) * T


def estimate_alpha(pts_list, plans, rate_hz=50, fallback="greedy") -> float:
    """Measure alpha in the PyBullet loop: one minus the time with every plan available at the start over the greedy-only time."""
    from .loopsim import run_episode
    greedy = sum(run_episode(p, None, 0.0, "none", rate_hz, fallback=fallback)["makespan"] for p in pts_list)
    planned = sum(run_episode(p, x, 0.0, "async", rate_hz, fallback=fallback)["makespan"] for p, x in zip(pts_list, plans))
    return float(1 - planned / greedy)
