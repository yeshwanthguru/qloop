"""Compare the instant scheduling model with the simulated PyBullet loop, and replay a stream with variable latencies.
Needs the `robot` extra.   python examples/model_vs_loop.py"""
from qloop import AerNoisyBackend
from qloop.loopsim import run_episode, stream_total_time
from qloop.model import estimate_alpha, stream_ratio
from qloop.qaoa import best_bitstring, make_makespan_instance, qaoa_circuit, tune
from qloop.replay import replay

N, BATCHES, SHOTS, RATE = 8, 8, 128, 50
backend = AerNoisyBackend(1.0)
insts = [make_makespan_instance(N, seed=500 + k) for k in range(BATCHES)]
pts, plans = [i.pts for i in insts], []
for k, inst in enumerate(insts):
    g, b, _ = tune(inst, 2, seed=k)
    plans.append(int(best_bitstring(inst, backend.run(qaoa_circuit(inst, g, b), SHOTS, seed=k).counts), 2))

greedy = sum(run_episode(p, None, 0.0, "none", RATE)["makespan"] for p in pts)
T = greedy / BATCHES
alpha = estimate_alpha(pts, plans, RATE)
print(f"batch duration T = {T:.2f} s, measured plan gain alpha = {alpha:.3f}\n")

print("asynchronous, parallel queue: total time / greedy-only")
print(" latency  lookahead   simulated   model")
for L in (1.0, 3.0, 8.0):
    for D in (1, 3):
        sim = stream_total_time(pts, plans, L, D, "async", RATE) / greedy
        print(f"{L:6.1f} s  {D:6d}      {sim:9.3f}  {stream_ratio(L, T, D, BATCHES, 'async', False, alpha):7.3f}")

samples = [6.5, 8.0, 9.5, 11.0, 7.2, 8.8]          # e.g. from qloop.measure
res = replay(pts, plans, samples, lookahead=3, mode="async", rate_hz=RATE, draws=5)
print("\nreplay with measured latencies (lookahead 3, asynchronous):")
for source in ("constant", "empirical", "lognormal"):
    r = res[source]
    print(f"  {source:9s} median {r['median_ratio']:.3f}   p10 {r['p10']:.3f}   p90 {r['p90']:.3f}")
