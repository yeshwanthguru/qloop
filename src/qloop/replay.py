"""Replay a stream of tasks with measured, variable planner latencies instead of one constant.

Real services do not answer in a constant time. Feed the samples from `qloop.measure.measure` (or any list of round-trip times in
seconds) and see how the stream behaves when each request draws its own latency, resampled from your measurements, drawn from a
lognormal fitted to them, or fixed at their median:

    from qloop.measure import measure
    from qloop.replay import replay
    res = replay(pts_list, plans, [s["latency_s"] for s in samples], lookahead=2, mode="async")
    print(res["empirical"]["median_ratio"])        # total time / greedy-only total time, median over draws
"""
import numpy as np


def fit_lognormal(samples):
    """(mu, sigma) of the log of the samples (maximum likelihood, sample standard deviation)."""
    x = np.asarray(samples, dtype=float)
    if len(x) < 2 or np.any(x <= 0):
        raise ValueError("need at least two positive latency samples")
    lx = np.log(x)
    return float(lx.mean()), float(lx.std(ddof=1))


def draw_latencies(samples, k, source, rng):
    """k latencies from `source`: 'empirical' (resample with replacement), 'lognormal' (fitted) or 'constant' (the median)."""
    x = np.asarray(samples, dtype=float)
    if source == "empirical":
        return rng.choice(x, k, replace=True)
    if source == "lognormal":
        mu, sigma = fit_lognormal(x)
        return rng.lognormal(mu, sigma, k)
    if source == "constant":
        return np.full(k, float(np.median(x)))
    raise ValueError("source must be 'empirical', 'lognormal' or 'constant'")


def replay(pts_list, plans, samples, lookahead, mode="async", rate_hz=50, serial_queue=False, fallback="greedy",
           sources=("constant", "empirical", "lognormal"), draws=5, seed=0) -> dict:
    """Total time of the stream divided by the greedy-only total, for each latency source.

    Returns {source: dict(ratios, median_ratio, p10, p90)} plus the key 'greedy_total'. The constant source uses one draw; the
    others use `draws` independent draws of one latency per request."""
    from .loopsim import run_episode, stream_total_time
    greedy = sum(run_episode(p, None, 0.0, "none", rate_hz, fallback=fallback)["makespan"] for p in pts_list)
    rng = np.random.default_rng(seed)
    out = {"greedy_total": greedy}
    for source in sources:
        ratios = []
        for _ in range(1 if source == "constant" else draws):
            lats = draw_latencies(samples, len(pts_list), source, rng)
            total = stream_total_time(pts_list, plans, lats, lookahead, mode, rate_hz, serial_queue, fallback)
            ratios.append(total / greedy)
        out[source] = dict(ratios=ratios, median_ratio=float(np.median(ratios)),
                           p10=float(np.quantile(ratios, 0.1)), p90=float(np.quantile(ratios, 0.9)))
    return out
