"""Watch a control-loop episode: records one episode and writes an animated GIF and a strip of snapshots.
Needs the `robot` and `viz` extras.   python examples/watch_episode.py [out.gif]
The dotted trail is the path driven before the plan arrived (greedy fallback), the solid trail the path under the plan."""
import sys

from qloop import AerNoisyBackend
from qloop.qaoa import best_by_true_cost, make_makespan_instance, qaoa_circuit, tune
from qloop.viz import record_episode, save_frames, save_gif

out = sys.argv[1] if len(sys.argv) > 1 else "episode.gif"
inst = make_makespan_instance(10, seed=788)
g, b, _ = tune(inst, 2, seed=11)
counts = AerNoisyBackend(1.0).run(qaoa_circuit(inst, g, b), 128, seed=1).counts
plan = best_by_true_cost(inst, counts)

ep = record_episode(inst.pts, plan, latency_s=1.0, mode="async")
print(f"makespan {ep.makespan:.2f} s, plan applied at {ep.t_switch:.2f} s" if ep.t_switch else f"makespan {ep.makespan:.2f} s")
save_gif(ep, out)
save_frames(ep, out.replace(".gif", "_frames.png"))
print("wrote", out, "and", out.replace(".gif", "_frames.png"))
