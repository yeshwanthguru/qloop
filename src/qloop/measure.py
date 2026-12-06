"""Measure the round-trip latency of your own planner service and turn it into an integration recommendation.

The decision rule (`qloop.rule.recommend`) needs the latency L of the service you will actually call. This module times
a few small calls, summarises them, and asks the rule what to do. It works with any `QuantumBackend`:

    from qloop.measure import measure, summarize, advise
    samples = measure(backend, circuit, repeats=5)
    print(summarize(samples))                      # n, median, p10, p90, ...
    print(advise(samples, task_s=3.3, queue="parallel"))

From the command line (real IBM hardware needs `pip install "qloop[ibm]"` and QISKIT_IBM_TOKEN in the environment;
every job goes through a QPU-time budget ledger):

    python -m qloop.measure --device ibm_marrakesh --jobs 5 --budget 60 --task-s 3.3
    python -m qloop.measure --simulate 8.0 --jobs 3 --task-s 3.3          # offline, with a modelled 8 s latency

A queue on a shared plan can take much longer than a minute; each job is waited for in turn.
"""
import argparse
import csv
import time

import numpy as np

from .rule import Recommendation, recommend


def round_trip(timing: dict, wall_s: float) -> float:
    """The latency one call cost the caller: client-side wall time when the backend reports it (`wall_s`, real devices),
    else the modelled total (`total`, simulators with a latency injector), else the measured wall time of the call."""
    for key in ("wall_s", "total"):
        if timing.get(key) is not None:
            return float(timing[key])
    return float(wall_s)


def measure(backend, circuit, repeats=5, shots=128, seed=0, on_sample=None) -> list:
    """Call `backend.run` repeatedly (one after another) and return one dict per call:
    latency_s, plus queue_s and exec_s when the backend reports them. Stops early, returning what it has, if the
    backend raises `BudgetExceeded`."""
    from .ibm_backend import BudgetExceeded
    out = []
    for k in range(repeats):
        t0 = time.perf_counter()
        try:
            r = backend.run(circuit, shots, seed + k)
        except BudgetExceeded:
            break
        wall = time.perf_counter() - t0
        row = dict(call=k, backend=r.backend, latency_s=round_trip(r.timing, wall),
                   queue_s=r.timing.get("queue_s"), exec_s=r.timing.get("exec_s", r.timing.get("exec")))
        out.append(row)
        if on_sample:
            on_sample(row)
    return out


def summarize(samples) -> dict:
    """n, min, p10, median, mean, p90 and max of the measured latencies (seconds)."""
    if not samples:
        raise ValueError("no samples")
    x = np.array([s["latency_s"] for s in samples], dtype=float)
    return dict(n=len(x), min=float(x.min()), p10=float(np.quantile(x, 0.1)), median=float(np.median(x)),
                mean=float(x.mean()), p90=float(np.quantile(x, 0.9)), max=float(x.max()))


def advise(samples, task_s, queue="parallel", quantile=0.5, block_fraction=0.15) -> Recommendation:
    """Ask `qloop.rule.recommend` using a quantile of the measured latencies (0.5 = median; 0.9 plans for slow calls)."""
    if not 0 <= quantile <= 1:
        raise ValueError("quantile must be in [0, 1]")
    L = float(np.quantile([s["latency_s"] for s in samples], quantile))
    return recommend(L, task_s, queue, block_fraction)


def _circuit(waypoints, seed=1):
    from .qaoa import make_instance, qaoa_circuit, tune
    inst = make_instance(waypoints, seed=seed)
    g, b, _ = tune(inst, 2, seed=0)
    return qaoa_circuit(inst, g, b)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m qloop.measure", description=__doc__.split("\n")[0])
    ap.add_argument("--device", default=None, help="IBM backend name (default: least busy with enough qubits)")
    ap.add_argument("--simulate", type=float, default=None, metavar="LATENCY_S",
                    help="offline: noisy simulator with a modelled latency instead of real hardware")
    ap.add_argument("--jobs", type=int, default=5, help="number of calls to time (default 5)")
    ap.add_argument("--waypoints", type=int, default=10, help="size of the QAOA test circuit (qubits, default 10)")
    ap.add_argument("--shots", type=int, default=128)
    ap.add_argument("--budget", type=float, default=60.0, help="QPU-time budget in seconds for real hardware (default 60)")
    ap.add_argument("--ledger", default="measure_ledger.json", help="job ledger file for real hardware")
    ap.add_argument("--task-s", type=float, default=None, help="batch duration T in seconds; adds a recommendation")
    ap.add_argument("--queue", choices=["parallel", "serial"], default="parallel")
    ap.add_argument("--quantile", type=float, default=0.5, help="latency quantile fed to the rule (default median)")
    ap.add_argument("--csv", default=None, help="write the samples to this CSV file")
    a = ap.parse_args(argv)

    circuit = _circuit(a.waypoints)
    if a.simulate is not None:
        from . import AerNoisyBackend, LatencyInjector
        backend = LatencyInjector(AerNoisyBackend(1.0), latency_s=a.simulate)
    else:
        from .ibm_backend import IBMLiveBackend, Ledger, get_service, pick_backend
        service = get_service()
        device = pick_backend(service, a.waypoints, a.device)
        backend = IBMLiveBackend(Ledger(a.ledger, a.budget), service, device, tag_prefix="measure")
        print(f"device {device.name}, budget {a.budget:.0f} s QPU time, {a.jobs} calls (each waits for its result)")

    samples = measure(backend, circuit, a.jobs, a.shots,
                      on_sample=lambda s: print(f"  call {s['call']}: {s['latency_s']:.2f} s", flush=True))
    if not samples:
        print("no calls completed")
        return samples
    st = summarize(samples)
    print(f"{st['n']} calls: median {st['median']:.2f} s, p10 {st['p10']:.2f} s, p90 {st['p90']:.2f} s, "
          f"range {st['min']:.2f} to {st['max']:.2f} s")
    if a.task_s:
        print("recommendation:", advise(samples, a.task_s, a.queue, a.quantile))
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(samples[0]))
            w.writeheader()
            w.writerows(samples)
        print("saved", a.csv)
    return samples


if __name__ == "__main__":
    main()
