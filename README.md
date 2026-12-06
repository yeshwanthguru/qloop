# qloop

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24891491.svg)](https://doi.org/10.5281/zenodo.24891491)

Put a quantum (or any other slow remote) planner inside a robot control loop, and measure what its latency costs.

Cloud quantum services answer in seconds, but a robot control loop ticks every few milliseconds. `qloop` is a small Python
library for studying that gap. It gives you one backend interface for ideal simulators, noisy simulators, offline models of
real IBM devices and real IBM Quantum hardware; a latency injector; a PyBullet control loop that can block on the planner, run
it asynchronously with a classical fallback, or announce tasks ahead of time (lookahead); QAOA for two-robot waypoint
assignment with classical baselines; and a decision rule that turns a measured latency into an integration recommendation.

> **Status: alpha (0.1.0).** The planner problem is a small, deliberately exactly-solvable one (two robots, up to about
> 20 qubits). The thresholds in the decision rule were measured in simulation and depend on the fallback planner. See
> [Limitations](#limitations).

## Install

```
pip install "qloop[robot] @ git+https://github.com/yeshwanthguru/qloop"          # core + PyBullet control loop
pip install "qloop[robot,ibm] @ git+https://github.com/yeshwanthguru/qloop"      # also offline device models and real IBM Quantum access
```
A release on PyPI is planned; until then install from GitHub as above.

From a clone of this repository, with the exact versions the tests were run against:

```
pip install -e ".[robot,ibm,dev]" -c constraints-tested.txt
python -m pytest -q
```

Python 3.10 or newer. `qiskit-aer` ships a native library; on Windows machines with Application Control policies it can be
blocked, and WSL2 works.

## Quick start

```python
from qloop import AerNoisyBackend, LatencyInjector
from qloop.qaoa import make_instance, tune, qaoa_circuit, score_counts

inst = make_instance(10, seed=1)                      # split 10 waypoints between two robots
gammas, betas, _ = tune(inst, 2)                      # QAOA depth 2, angles tuned on an exact simulation
circuit = qaoa_circuit(inst, gammas, betas)

backend = LatencyInjector(AerNoisyBackend(1.0), latency_s=8.0)   # noisy simulator plus an 8 s queue
result = backend.run(circuit, shots=128, seed=0)
print(score_counts(inst, result.counts)["ar_best"], result.timing["total"])
```

Runnable examples in [`examples/`](examples):

| File | What it shows |
|---|---|
| `quickstart.py` | QAOA on ideal and noisy simulators against random sampling and local search, and an injected latency |
| `latency_in_the_loop.py` | total time of a task stream with blocking and asynchronous integration, with and without lookahead (needs PyBullet) |
| `decision_rule.py` | the decision rule for a few latencies and queue types |

## What is in the package

| Module | Purpose |
|---|---|
| `qloop.backend`, `qloop.aer_backends` | `QuantumBackend` interface, ideal and noisy Aer simulators, `LatencyInjector` (modelled or slept delay) |
| `qloop.device_backend` | offline simulation of a real device from IBM's published calibration snapshots (no account needed) |
| `qloop.ibm_backend` | real IBM Quantum hardware with a hard QPU-time budget and a job ledger; credentials only from the environment |
| `qloop.qaoa`, `qloop.classical` | two-robot waypoint-assignment instances, QAOA circuits and tuning, random sampling and local-search baselines |
| `qloop.loopsim` | PyBullet control loop: `run_episode` (virtual clock), `stream_total_time` (task streams with lookahead and a serial or parallel queue), `run_episode_live` (real-time loop against a live planner) |
| `qloop.live` | `LivePlanner`: runs a backend call in a background thread so the loop keeps ticking |
| `qloop.rule` | `recommend(latency_s, task_s, queue)`: block, run asynchronously, run with lookahead, or skip the quantum call |
| `qloop.mitigation`, `qloop.circuits` | readout mitigation and zero-noise extrapolation helpers, small test circuits |

### Integration modes

* **Blocking**: the robots stop until the plan arrives.
* **Asynchronous**: the robots follow a greedy fallback and switch to the plan when it arrives.
* **Lookahead**: the request for the plan of task *k* is sent while task *k − D* is still running, so a latency of up to about
  *D* task durations can be hidden. `fallback` selects the planner used while no plan has arrived (`"greedy"`, `"split"`, `"order"`).

### Decision rule

```python
from qloop.rule import recommend
print(recommend(latency_s=10.0, task_s=3.3, queue="parallel"))
# async_lookahead (lookahead 4): L/T = 3.03 with a parallel queue: run asynchronously and announce tasks at least 4 ahead
```

Blocking is worth it only if the latency is below about 15% of the task duration; with a serial service queue and a latency of
about one task duration or more, lookahead cannot help and the call should be skipped. Pass `block_fraction` to use your own
measured threshold.

### Real hardware

```
export QISKIT_IBM_TOKEN="..."          # never commit this; optional: QISKIT_IBM_INSTANCE
```

```python
from qloop.ibm_backend import Ledger, IBMLiveBackend, get_service, pick_backend
service = get_service()
backend = IBMLiveBackend(Ledger("ledger.json", budget_s=60), service, pick_backend(service, 14))
```

Every submission goes through the ledger, which refuses a job that would exceed the QPU-time budget you set. Combine it with
`qloop.live.LivePlanner` and `qloop.loopsim.run_episode_live` for a real-time closed loop.

## Limitations

* The robots are PyBullet point robots, the task is one assignment problem, and most results come from simulation. Real hardware
  was used for one device family, one free-plan queue and two live sessions.
* The decision-rule thresholds were measured on simulated planners with a coarse latency grid, and the size of the quantum plan's
  gain depends strongly on how good the fallback planner is. Re-measure for your system.
* Noisy-simulator results can differ in the third decimal between library versions.

## Citing

If you use `qloop`, please cite it using `CITATION.cff` (GitHub's "Cite this repository" button reads it).

Archived on Zenodo: [10.5281/zenodo.24891491](https://doi.org/10.5281/zenodo.24891491) (concept DOI, always the latest version).

## License

Apache-2.0, see [LICENSE](LICENSE).
