"""How much does a slow planner help or hurt a stream of robot tasks?  Needs the `robot` extra (PyBullet).

For a stream of task batches we compare total time with the quantum plan against greedy-only planning, for blocking and
asynchronous integration, with and without lookahead.  A ratio below 1 means the plan helped.
   python examples/latency_in_the_loop.py"""
from qloop import AerNoisyBackend
from qloop.loopsim import run_episode, stream_total_time
from qloop.qaoa import best_bitstring, make_makespan_instance, qaoa_circuit, tune

N, BATCHES, SHOTS, RATE = 8, 8, 128, 50
backend = AerNoisyBackend(1.0)
insts = [make_makespan_instance(N, seed=500 + k) for k in range(BATCHES)]
pts, plans = [i.pts for i in insts], []
for k, inst in enumerate(insts):
    g, b, _ = tune(inst, 2, seed=k)
    plans.append(int(best_bitstring(inst, backend.run(qaoa_circuit(inst, g, b), SHOTS, seed=k).counts), 2))

greedy = sum(run_episode(p, None, 0.0, "none", RATE)["makespan"] for p in pts)
T = greedy / BATCHES
print(f"{BATCHES} batches of {N} waypoints; greedy-only takes {greedy:.1f} s ({T:.1f} s per batch)\n")
print("latency  blocking  async D=1  async D=3   (total time / greedy-only, parallel queue)")
for L in (0.2, 1.0, 3.0, 8.0):
    blk = stream_total_time(pts, plans, L, 1, "sync", RATE) / greedy
    a1 = stream_total_time(pts, plans, L, 1, "async", RATE) / greedy
    a3 = stream_total_time(pts, plans, L, 3, "async", RATE) / greedy
    print(f"{L:5.1f} s  {blk:8.2f}  {a1:9.2f}  {a3:9.2f}")
print("\nSerial queue, async D=3:", ", ".join(
    f"L={L}s {stream_total_time(pts, plans, L, 3, 'async', RATE, serial_queue=True) / greedy:.2f}" for L in (1.0, 3.0, 8.0)))
