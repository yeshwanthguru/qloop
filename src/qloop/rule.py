"""A decision rule for integrating a slow remote planner into a control loop.

The default thresholds were measured in simulation: blocking was harmful
once the stall exceeded roughly 15% of the batch duration T (10 to 30% on the coarse latency grid), a serial service queue
removes any gain from lookahead once the latency L is about T or more, and with a parallel queue a lookahead of depth
D >= L / T hides the latency. They were measured on simulated planners and robots and a coarse latency grid, and depend
on the fallback planner. Treat them as a starting point and re-measure for your own system (see `block_fraction`).
"""
import math
from dataclasses import dataclass


@dataclass
class Recommendation:
    mode: str          # "block", "async", "async_lookahead" or "skip"
    lookahead: int     # tasks to announce ahead (0 when not needed)
    reason: str

    def __str__(self):
        return f"{self.mode} (lookahead {self.lookahead}): {self.reason}"


def recommend(latency_s: float, task_s: float, queue: str = "parallel", block_fraction: float = 0.15) -> Recommendation:
    """Recommend how to call a remote planner.

    latency_s      : round-trip latency L of the planner service (submission to result), seconds
    task_s         : duration T of one batch of robot motion that the plan applies to, seconds
    queue          : "parallel" if requests are served independently, "serial" if they wait for each other
    block_fraction : stall (as a fraction of T) above which a blocking call is not worth it; default 0.15, measured in simulation
    """
    if latency_s < 0 or task_s <= 0:
        raise ValueError("latency_s must be >= 0 and task_s > 0")
    if queue not in ("parallel", "serial"):
        raise ValueError("queue must be 'parallel' or 'serial'")
    ratio = latency_s / task_s
    if ratio <= block_fraction:
        return Recommendation("block", 0, f"L/T = {ratio:.2f} is within {block_fraction:.0%} of a task; a blocking call costs little")
    if queue == "serial" and ratio >= 1.0:
        return Recommendation("skip", 0, f"L/T = {ratio:.2f} with a serial queue: lookahead cannot hide it, so skip the call")
    if ratio < 1.0:
        return Recommendation("async", 0, f"L/T = {ratio:.2f}: run asynchronously with the fallback; the plan arrives within a task")
    depth = math.ceil(ratio)
    return Recommendation("async_lookahead", depth,
                          f"L/T = {ratio:.2f} with a parallel queue: run asynchronously and announce tasks at least {depth} ahead")
