"""Measure the round-trip latency of a planner service and ask the decision rule what to do about it.
This offline version uses a noisy simulator with a modelled 8 s latency; swap in `IBMLiveBackend` (see the README) or run
`python -m qloop.measure --device <name> --jobs 5 --task-s 3.3` to time a real device.   python examples/measure_latency.py"""
from qloop import AerNoisyBackend, LatencyInjector
from qloop.measure import advise, measure, summarize
from qloop.qaoa import make_instance, qaoa_circuit, tune

inst = make_instance(10, seed=1)
g, b, _ = tune(inst, 2, seed=0)
circuit = qaoa_circuit(inst, g, b)

backend = LatencyInjector(AerNoisyBackend(1.0), latency_s=8.0)
samples = measure(backend, circuit, repeats=4)
st = summarize(samples)
print(f"{st['n']} calls: median {st['median']:.2f} s (p10 {st['p10']:.2f}, p90 {st['p90']:.2f})")
for queue in ("parallel", "serial"):
    print(f"  {queue:8s} queue, T = 3.3 s ->", advise(samples, task_s=3.3, queue=queue))
