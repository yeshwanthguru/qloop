"""Watch the control loop: record an episode and draw it as an animated GIF or a strip of frames.

Needs the `robot` extra (PyBullet, to run the episode) and the `viz` extra (matplotlib, to draw it):

    from qloop.qaoa import make_makespan_instance
    from qloop.viz import record_episode, save_gif, save_frames

    inst = make_makespan_instance(10, seed=788)
    ep = record_episode(inst.pts, plan, latency_s=1.0, mode="async")      # plan: an assignment bitmask, or None
    save_gif(ep, "episode.gif")                                           # real-time animation
    save_frames(ep, "frames.png")                                         # five snapshots side by side

Dotted trails are the path driven while no plan was available (the fallback, or idle time in blocking mode); solid trails
are the path driven under the plan. Waypoints turn grey once they are visited.
"""
from dataclasses import dataclass, field

import numpy as np

from .qaoa import STARTS

ROBOT_COLORS = ("#1b6ca8", "#d95f02")
WAYPOINT_TODO, WAYPOINT_DONE = "#404040", "#cccccc"


@dataclass
class Episode:
    """One recorded control-loop episode. `ticks` holds (t, positions, unvisited, plan_active) after every control tick."""
    pts: np.ndarray
    mode: str
    latency_s: float
    rate_hz: float
    makespan: float
    plan_used: bool
    stall: float = 0.0          # seconds the robots idled waiting for the plan (blocking mode)
    ticks: list = field(default_factory=list)

    @property
    def t_switch(self):
        """Time at which the robots switched to the plan, or None if the plan was never applied."""
        return next((t for t, _, _, up in self.ticks if up), None)


def record_episode(pts, plan, latency_s, mode="async", rate_hz=50, fallback="greedy", **kw) -> Episode:
    """Run one episode in the PyBullet loop (see `qloop.loopsim.run_episode`) and keep every tick for drawing."""
    from . import loopsim
    ticks = []
    res = loopsim.run_episode(pts, plan, latency_s, mode, rate_hz, fallback=fallback,
                              on_tick=lambda t, pos, unv, up: ticks.append((t, pos.copy(), unv.copy(), bool(up))), **kw)
    return Episode(np.asarray(pts), mode, latency_s, rate_hz, res["makespan"], res["plan_used"], res.get("stall", 0.0), ticks)


def _figure(size):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    fig = Figure(figsize=size)
    FigureCanvasAgg(fig)
    return fig


def _style(ax):
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


def _draw(ax, ep, i):
    """Draw the state after tick i onto ax; returns the artists' title text."""
    t, pos, unv, up = ep.ticks[i]
    ax.scatter(ep.pts[:, 0], ep.pts[:, 1], s=70, c=[WAYPOINT_TODO if u else WAYPOINT_DONE for u in unv], zorder=2)
    switched = sum(1 for _, _, _, u in ep.ticks[:i + 1] if not u)        # ticks driven without a plan
    for r in (0, 1):
        path = np.array([STARTS[r]] + [q[r] for _, q, _, _ in ep.ticks[:i + 1]])
        ax.plot(path[:switched + 1, 0], path[:switched + 1, 1], color=ROBOT_COLORS[r], lw=1.4, ls=":")
        ax.plot(path[switched:, 0], path[switched:, 1], color=ROBOT_COLORS[r], lw=1.8)
        ax.plot([pos[r][0]], [pos[r][1]], "o", color=ROBOT_COLORS[r], ms=11, zorder=3)
    return t, up


def save_gif(ep: Episode, path, every=5, fps=10, max_idle_frames=100):
    """Write an animated GIF. With the default 50 Hz loop, every=5 and fps=10 play back in real time. In blocking mode the
    robots first idle at their starts while the plan is awaited; those frames are shown too (at most `max_idle_frames`,
    played faster if the wait is longer)."""
    from matplotlib.animation import FuncAnimation, PillowWriter
    if not ep.ticks:
        raise ValueError("the episode has no ticks to draw")
    frames = list(range(0, len(ep.ticks), every)) + [len(ep.ticks) - 1]
    n_idle = min(int(round(ep.stall * fps)), max_idle_frames) if ep.stall > 0 else 0
    fig = _figure((4.6, 4.6))
    ax = fig.add_subplot()

    def update(f):
        ax.clear()
        _style(ax)
        if f < n_idle:                                           # blocked: nothing moves until the plan arrives
            ax.scatter(ep.pts[:, 0], ep.pts[:, 1], s=70, c=WAYPOINT_TODO, zorder=2)
            for r in (0, 1):
                ax.plot([STARTS[r][0]], [STARTS[r][1]], "o", color=ROBOT_COLORS[r], ms=11, zorder=3)
            ax.set_title(f"t = {ep.stall * f / max(n_idle, 1):.2f} s   {ep.mode}   waiting for the plan")
            return []
        f -= n_idle
        t, up = _draw(ax, ep, frames[f])
        ax.set_title(f"t = {t:.2f} s   {ep.mode}   " + ("following PLAN" if up else "greedy fallback"))
        return []

    FuncAnimation(fig, update, frames=n_idle + len(frames)).save(str(path), writer=PillowWriter(fps=fps))
    return path


def snapshot_indices(ep: Episode, n=5):
    """Tick indices for a strip of n snapshots: start, just before the switch, just after, midway, end."""
    times = np.array([t for t, _, _, _ in ep.ticks])
    t_end, ts = times[-1], ep.t_switch
    if ts is None or n != 5:
        picks = np.linspace(times[0], t_end, n)
    else:
        picks = np.array([times[0], 0.9 * ts, ts + 0.4, 0.5 * (ts + t_end), t_end])
    return [int(np.argmin(np.abs(times - p))) for p in picks]


def save_frames(ep: Episode, path, n=5, dpi=200):
    """Write one PNG with n snapshots of the episode side by side."""
    if not ep.ticks:
        raise ValueError("the episode has no ticks to draw")
    idx = snapshot_indices(ep, n)
    fig = _figure((2.5 * len(idx), 2.9))
    for k, i in enumerate(idx):
        ax = fig.add_subplot(1, len(idx), k + 1)
        _style(ax)
        t, up = _draw(ax, ep, i)
        ax.set_title(f"t = {t:.2f} s  ({'plan' if up else 'fallback'})", fontsize=9)
    fig.tight_layout()
    fig.savefig(str(path), dpi=dpi, bbox_inches="tight")
    return path
