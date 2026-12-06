"""Quickstart: run QAOA for two-robot waypoint assignment on an ideal and a noisy simulator, compare it with classical
baselines, and see what an injected latency does to the timing.   python examples/quickstart.py"""
from qloop import AerIdealBackend, AerNoisyBackend, LatencyInjector
from qloop.classical import local_search, random_sampling
from qloop.qaoa import make_instance, qaoa_circuit, score_counts, tune

N, SHOTS, P = 14, 128, 2
inst = make_instance(N, seed=1)
gammas, betas, _ = tune(inst, P, seed=0)           # angles tuned on an exact noise-free simulation
circuit = qaoa_circuit(inst, gammas, betas)

print(f"{N} waypoints, QAOA depth {P}, {SHOTS} shots; approximation ratio 1.0 = optimal split")
for backend in (AerIdealBackend(), AerNoisyBackend(1.0)):
    result = backend.run(circuit, SHOTS, seed=0)
    m = score_counts(inst, result.counts)
    print(f"  {backend.name:16s} best-of-shots {m['ar_best']:.3f}   mean sample {m['ar_mean']:.3f}")
print(f"  {'random sampling':16s} best-of-shots {random_sampling(inst, SHOTS, 0):.3f}")
print(f"  {'local search':16s} best {local_search(inst):.3f}")

slow = LatencyInjector(AerNoisyBackend(1.0), latency_s=8.0)     # modelled, not slept (real_sleep=True to block)
r = slow.run(circuit, SHOTS, seed=0)
print(f"\nWith an injected 8 s queue latency the call takes {r.timing['total']:.1f} s in total "
      f"({r.timing['exec']:.2f} s compute): far beyond a 20 ms control tick.")
