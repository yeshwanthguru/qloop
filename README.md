<h1 align="center">qloop</h1>

<p align="center">
  <b>Put a quantum (or any other slow remote) planner inside a robot control loop,<br>and measure what its latency costs.</b>
</p>

<p align="center">
  <a href="https://github.com/yeshwanthguru/qloop/actions/workflows/tests.yml"><img alt="tests" src="https://github.com/yeshwanthguru/qloop/actions/workflows/tests.yml/badge.svg"></a>
  <a href="https://doi.org/10.5281/zenodo.24891491"><img alt="DOI" src="https://zenodo.org/badge/DOI/10.5281/zenodo.24891491.svg"></a>
  <img alt="license" src="https://img.shields.io/badge/license-Apache--2.0-blue">
  <img alt="python" src="https://img.shields.io/badge/python-3.10%2B-3776AB">
  <img alt="Qiskit" src="https://img.shields.io/badge/Qiskit-2.x-6929C4">
  <img alt="PyBullet" src="https://img.shields.io/badge/PyBullet-3.2-orange">
</p>

<p align="center">
  <img src="docs/modes.png" alt="Blocking, asynchronous and lookahead integration of a slow planner into a robot control loop" width="100%">
</p>

Cloud quantum services answer in seconds, but a robot control loop ticks every few milliseconds. `qloop` is a small Python
library for studying that gap. It gives you one backend interface for ideal simulators, noisy simulators, offline models of
real IBM devices and real IBM Quantum hardware; a latency injector; a PyBullet control loop that can block on the planner, run
it asynchronously with a classical fallback, or announce tasks ahead of time (lookahead); QAOA for two-robot waypoint
assignment with classical baselines; and a decision rule that turns a measured latency into an integration recommendation.

> **Status: alpha (0.1.0).** The planner problem is a small, deliberately exactly-solvable one (two robots, up to about
> 20 qubits). The thresholds in the decision rule were measured in simulation and depend on the fallback planner. See
> [Limitations](#limitations).

## At a glance

| | |
|---|---|
| **4 backends, 1 interface** | ideal simulator, noisy simulator, offline model of a real IBM device, real IBM Quantum hardware, plus a latency injector for any of them |
| **3 integration modes** | blocking, asynchronous with a fallback, and lookahead (announce tasks ahead of time) |
| **0.15 T** | default stall, as a fraction of the batch duration T, above which a blocking call is not worth it |
| **L about T** | with a serial service queue, the latency at which lookahead stops helping |
| **a hard budget** | every real-hardware call goes through a ledger that refuses a job that would exceed the QPU time you set |
| **70 tests** | run on Python 3.11 and 3.12 in CI (one more runs when a GPU is available) |

## How it fits together

<p align="center">
  <img src="docs/architecture.png" alt="Planner, one backend interface with four backends, latency injector, control loop with three integration modes, and the tools around it" width="90%">
</p>

### Classes

Every backend, simulated or real, answers the same `run` call, so a planner never needs to know which one it uses.
`LatencyInjector` wraps any of them, `IBMLiveBackend` charges every job to a `Ledger`, and `LivePlanner` runs a backend call in a
background thread so the control loop keeps ticking.

```mermaid
classDiagram
    direction LR
    class QuantumBackend {
        <<abstract>>
        +name
        +run(circuit, shots, seed) RunResult
    }
    class RunResult {
        +counts
        +shots
        +backend
        +timing
    }
    class AerIdealBackend
    class AerNoisyBackend {
        +noise_scale
    }
    class FakeDeviceBackend {
        +device
    }
    class IBMLiveBackend {
        +run(circuit, shots, seed) RunResult
    }
    class LatencyInjector {
        +inner
        +latency_s
        +per_shot_s
        +real_sleep
    }
    class Ledger {
        +budget_s
        +charged()
        +check()
        +add(job)
    }
    class LivePlanner {
        +start()
        +poll()
        +wait()
        +error
        +latency_s
    }
    QuantumBackend <|-- AerIdealBackend
    QuantumBackend <|-- AerNoisyBackend
    QuantumBackend <|-- FakeDeviceBackend
    QuantumBackend <|-- LatencyInjector
    QuantumBackend <|.. IBMLiveBackend : same run call
    LatencyInjector o-- QuantumBackend : wraps any backend
    IBMLiveBackend --> Ledger : every job is charged
    LivePlanner o-- QuantumBackend : calls run in a thread
    QuantumBackend ..> RunResult : returns
```

The planning, analysis and viewing modules work on a few plain data objects. Arrows read "uses" or "produces":

```mermaid
classDiagram
    direction LR
    class Instance {
        <<qloop.qaoa>>
        +n
        +pts
        +J
        +C
        +T
    }
    class ThreeRobotInstance {
        <<qloop.three_robot>>
        +m
        +n
        +C
        +T
        +rho
    }
    class Episode {
        <<qloop.viz>>
        +pts
        +mode
        +makespan
        +stall
        +ticks
        +t_switch
    }
    class Recommendation {
        <<qloop.rule>>
        +mode
        +lookahead
        +reason
    }
    class ExactResult {
        <<qloop.exact>>
        +bitmask
        +energy
        +status
        +optimal
    }
    class loopsim {
        <<module>>
        +run_episode()
        +stream_total_time()
        +run_episode_live()
    }
    class model {
        <<module>>
        +stream_ratio()
        +estimate_alpha()
        +block_threshold()
    }
    class replay {
        <<module>>
        +replay()
        +fit_lognormal()
    }
    class classical {
        <<module>>
        +local_search()
        +sa_true()
        +exact_enumeration()
    }
    class viz {
        <<module>>
        +record_episode()
        +save_gif()
        +save_frames()
    }
    class measure {
        <<module>>
        +measure()
        +summarize()
        +advise()
    }
    class rule {
        <<module>>
        +recommend()
    }
    loopsim ..> Instance : plans for
    classical ..> Instance : baselines for
    ExactResult ..> Instance : solves
    model ..> loopsim : estimate_alpha runs it
    replay ..> loopsim : variable latency
    viz ..> loopsim : on_tick records
    viz --> Episode : produces
    measure ..> rule : advise calls
    rule --> Recommendation : returns
    ThreeRobotInstance ..> classical : own baselines
```

### Sequences

A live closed loop against real hardware. The robots never wait for the quantum call in asynchronous mode; they follow the
fallback until `poll()` returns a plan, and a failed or refused call simply means no plan.

```mermaid
sequenceDiagram
    autonumber
    participant L as run_episode_live
    participant P as LivePlanner
    participant B as IBMLiveBackend
    participant G as Ledger
    participant Q as IBM Quantum
    L->>P: start()
    P-->>L: returns at once
    par the call, in a background thread
        P->>B: run(circuit, shots, seed)
        B->>G: check()
        alt the job would exceed the budget
            B-->>P: BudgetExceeded, so no plan
        else within the budget
            B->>G: add(job)
            B->>Q: submit and wait
            Q-->>B: counts, queue and execution times
            B-->>P: RunResult
            P->>P: decode(counts) into a plan
        end
    and the control loop keeps ticking
        loop every tick until the plan arrives
            L->>P: poll()
            P-->>L: None, robots follow the greedy fallback
        end
        L->>P: poll()
        P-->>L: the plan, robots switch to it
    end
```

From a measured latency to a recommendation, and a check before you rely on it:

```mermaid
sequenceDiagram
    actor U as You
    participant M as qloop.measure
    participant B as backend
    participant R as qloop.rule
    participant S as qloop.replay and qloop.model
    U->>M: measure(backend, circuit, repeats)
    loop for each call
        M->>B: run(circuit, shots, seed)
        B-->>M: RunResult with timing
    end
    M-->>U: samples, one latency per call
    U->>M: advise(samples, task_s, queue, quantile)
    M->>R: recommend(latency, task_s, queue)
    R-->>M: Recommendation (mode, lookahead, reason)
    M-->>U: Recommendation
    opt check it first
        U->>S: replay(...) or stream_ratio(...)
        S-->>U: predicted total time against greedy-only
    end
```

Recording and watching an episode, then predicting the same stream without running it:

```mermaid
sequenceDiagram
    actor U as You
    participant V as qloop.viz
    participant S as loopsim.run_episode
    participant P as PyBullet
    participant M as qloop.model
    U->>V: record_episode(pts, plan, latency_s, mode)
    V->>S: run_episode(..., on_tick)
    loop every control tick
        S->>P: set velocities, stepSimulation()
        P-->>S: robot positions
        S-->>V: on_tick(t, positions, unvisited, plan_active)
    end
    S-->>V: makespan, plan_used, stall
    V-->>U: Episode
    U->>V: save_gif(episode) or save_frames(episode)
    Note over V: blocking mode also draws the idle wait
    V-->>U: episode.gif, frames.png
    U->>M: estimate_alpha(pts_list, plans)
    M->>S: run_episode(plan) and run_episode(greedy)
    S-->>M: makespans
    M-->>U: alpha
    U->>M: stream_ratio(L, T, D, N, mode, serial, alpha)
    M-->>U: predicted total time against greedy-only
```

## Results from the examples

<table>
<tr>
<td width="50%" valign="top">
<img src="docs/latency_vs_total_time.png" alt="Total time of a stream of task batches relative to greedy-only planning against planner latency, for blocking and asynchronous integration">
<br><sub><b>Latency in the loop.</b> Total time of an 8-batch stream relative to greedy-only planning (below 1 means the plan helped), on a noisy simulator. A blocking call gets steadily worse as latency grows; asynchronous integration stays at or below greedy in these runs, and a serial queue (dashed) loses the lookahead benefit once latency is about one batch duration.</sub>
</td>
<td width="50%" valign="top">
<img src="docs/qaoa_vs_noise.png" alt="Best-of-128-shots approximation ratio against noise scale for 10, 12 and 14 waypoints">
<br><sub><b>QAOA against noise.</b> Best-of-128-shots approximation ratio on the noisy simulator for 10, 12 and 14 waypoints (mean of 8 instances each). Quality falls as the noise scale grows and the advantage over random sampling (dotted) shrinks, faster for larger problems.</sub>
</td>
</tr>
<tr>
<td width="50%" valign="top">
<img src="docs/model_vs_loop.png" alt="Total time against latency from the simulated loop and from the instant scheduling model, for lookahead 1 and 3">
<br><sub><b>Predict, then check.</b> The instant model in <code>qloop.model</code> against the simulated loop for the same stream, using the plan gain measured in the loop. Over these 20 latency and lookahead combinations the mean absolute difference is 0.006 and the largest is 0.043.</sub>
</td>
<td width="50%" valign="top">
<img src="docs/replay.png" alt="A histogram of 30 example latency samples and the spread of stream totals when latencies are resampled, drawn from a lognormal fit, or fixed at the median">
<br><sub><b>Variable latency.</b> Real services do not answer in a constant time. <code>qloop.replay</code> draws each request's latency from your measurements (here 30 example samples): the total time then varies from draw to draw, a spread that a single median latency hides.</sub>
</td>
</tr>
</table>

<p align="center">
  <img src="docs/decision_rule.png" alt="What the decision rule recommends for each ratio of latency to batch duration, for a parallel and a serial queue" width="85%">
</p>

<p align="center"><sub><b>The decision rule.</b> What <code>qloop.rule.recommend</code> returns as the ratio of latency L to batch duration T grows, for a parallel and a serial service queue.</sub></p>

### What the robots do

<table>
<tr>
<td align="center" width="50%">
<img src="docs/episode.gif" alt="Animated asynchronous episode" width="320">
<br><sub><b>Asynchronous, 1 s latency.</b> The robots follow the greedy fallback (dotted), then switch to the plan (solid): done at 2.3 s.</sub>
</td>
<td align="center" width="50%">
<img src="docs/episode_blocking.gif" alt="Animated blocking episode with an 8 s latency" width="320">
<br><sub><b>Blocking, 8 s latency.</b> The same instance and plan, but the robots wait for the plan before moving: done at 10.3 s.</sub>
</td>
</tr>
</table>

All figures come from [`examples/make_figures.py`](examples/make_figures.py) and take several minutes to regenerate
(`pip install matplotlib` first). They are small simulations, not benchmarks of your system.

## Install

```
pip install "qloop[robot] @ git+https://github.com/yeshwanthguru/qloop"          # core + PyBullet control loop
pip install "qloop[robot,ibm] @ git+https://github.com/yeshwanthguru/qloop"      # also offline device models and real IBM Quantum access
pip install "qloop[robot,viz] @ git+https://github.com/yeshwanthguru/qloop"      # also the episode viewer (matplotlib)
```
A release on PyPI is planned; until then install from GitHub as above.

From a clone of this repository, with the exact versions the tests were run against:

```
pip install -e ".[robot,ibm,viz,dev]" -c constraints-tested.txt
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
| `measure_latency.py` | time a planner service and ask the rule what to do about its latency (offline demo) |
| `model_vs_loop.py` | the instant scheduling model against the simulated loop, and a stream replayed with variable measured latencies (needs PyBullet) |
| `watch_episode.py` | record one control-loop episode and write a GIF and a strip of snapshots (needs the `viz` extra) |
| `make_figures.py` | regenerates the figures in `docs/` (needs PyBullet and `pip install matplotlib`) |

## What is in the package

| Module | Purpose |
|---|---|
| `qloop.backend`, `qloop.aer_backends` | `QuantumBackend` interface, ideal and noisy Aer simulators, `LatencyInjector` (modelled or slept delay) |
| `qloop.device_backend` | offline simulation of a real device from IBM's published calibration snapshots (no account needed) |
| `qloop.ibm_backend` | real IBM Quantum hardware with a hard QPU-time budget and a job ledger; credentials only from the environment |
| `qloop.qaoa`, `qloop.classical` | two-robot waypoint-assignment instances, QAOA circuits and tuning; random sampling, local search and simulated-annealing baselines, and the exact optimum by enumeration |
| `qloop.three_robot` | a second problem class: balanced assignment of waypoints to three robots, with QAOA, scoring and classical baselines (not wired into the two-robot PyBullet loop) |
| `qloop.gpu` | optional CuPy version of the QAOA angle tuning for 16 to 20 qubits |
| `qloop.bloch` | single-qubit Bloch vectors of a circuit, exact and from X, Y, Z tomography counts, to see how noise shrinks the state |
| `qloop.exact` | exact solution of the plain Ising instance as a mixed-integer program (HiGHS through scipy), well beyond the sizes enumeration reaches |
| `qloop.loopsim` | PyBullet control loop: `run_episode` (virtual clock), `stream_total_time` (task streams with lookahead and a serial or parallel queue), `run_episode_live` (real-time loop against a live planner) |
| `qloop.live` | `LivePlanner`: runs a backend call in a background thread so the loop keeps ticking |
| `qloop.rule` | `recommend(latency_s, task_s, queue)`: block, run asynchronously, run with lookahead, or skip the quantum call |
| `qloop.model` | instant scheduling model: predicted total time from L, T, lookahead, queue type and the plan's gain alpha (`stream_ratio`, `estimate_alpha`, `block_threshold`) |
| `qloop.replay` | replay a stream with latencies drawn from your measurements (resampled, lognormal or constant) instead of one constant |
| `qloop.measure` | `measure`, `summarize`, `advise`: time the round trip of your own service and feed it to the rule; also `python -m qloop.measure` |
| `qloop.viz` | `record_episode`, `save_gif`, `save_frames`: draw a control-loop episode as an animation or a strip of snapshots |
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

### Predict, then check

`qloop.model` gives the total time of a stream in microseconds instead of a PyBullet run, from the latency L, the batch duration T,
the lookahead D, the queue type and the plan's gain alpha. `estimate_alpha` measures alpha in the loop:

```python
from qloop.model import estimate_alpha, stream_ratio, full_gain_latency

alpha = estimate_alpha(pts_list, plans)                                   # plan gain, measured in the loop
stream_ratio(L=8.0, T=2.6, D=3, N=8, mode="async", serial=False, alpha=alpha)   # about 0.97 of the greedy-only time
full_gain_latency(T=2.6, D=3, alpha=alpha)                                # longest latency lookahead 3 fully hides
```

In [`examples/model_vs_loop.py`](examples/model_vs_loop.py) the model matches the simulated loop to within 0.04 on the
asynchronous grid it tries (mean 0.006; see the figure above). Treat it as a fast approximation and check it on your own system. Real services do not answer in a
constant time, so `qloop.replay.replay` runs a stream with latencies resampled from your measurements, drawn from a lognormal
fitted to them, or fixed at their median; `qloop.loopsim.stream_total_time` also accepts one latency per request.

### Reference solutions

```python
from qloop.classical import exact_enumeration, sa_true, sa_surrogate_rerank, true_ratio
from qloop.exact import solve

inst = make_makespan_instance(12, seed=1)
true_ratio(inst, sa_true(inst, budget=128))            # simulated annealing on the true cost; 1.0 is optimal
true_ratio(inst, exact_enumeration(inst))              # certified optimum, 1.0

res = solve(make_instance(30, seed=1), time_limit_s=60)   # exact Ising ground state beyond what enumeration reaches
print(res.energy, res.optimal)
```

### Three robots, GPU tuning and Bloch vectors

```python
from qloop import AerNoisyBackend
from qloop.three_robot import make_instance, tune, qaoa_circuit, score_counts      # 2 qubits per waypoint, 5 to 7 waypoints
inst = make_instance(6, seed=1)
counts = AerNoisyBackend(1.0).run(qaoa_circuit(inst, *tune(inst, 2)), 128, seed=0).counts
print(score_counts(inst, counts))        # ar_best, ar_mean, p_opt, makespan_ratio, rank_frac of the best sampled plan
```

<table>
<tr>
<td align="center" width="50%">
<img src="docs/three_robots.png" alt="Seven waypoints split between three robots by a QAOA plan, with each robot's nearest-neighbour tour" width="300">
<br><sub>A QAOA plan for 7 waypoints and three robots (squares are the starts).</sub>
</td>
<td align="center" width="50%">
<img src="docs/bloch.png" alt="Length of each qubit's Bloch vector for an 8-qubit QAOA circuit: exact, ideal simulator, noisy x1 and noisy x4" width="380">
<br><sub>Noise shrinks each qubit's Bloch vector (<code>qloop.bloch</code>).</sub>
</td>
</tr>
</table>

`qloop.gpu.tune` is a drop-in for `qloop.qaoa.tune` on a CUDA GPU (install the CuPy build that matches your CUDA version). It
returns the same angles to floating-point rounding and is not worth it for small problems: on one laptop GPU it took 9 s for
16 and for 18 qubits against 13 s and 61 s on the CPU, and was slower below about 15 qubits.
`qloop.bloch.exact_bloch`, `tomography_circuits` and `bloch_from_counts` give each qubit's Bloch vector exactly and from X, Y, Z
measurements; noise shrinks the vectors, which is a quick way to see what a device does to a circuit.

### Watch an episode

```python
from qloop.viz import record_episode, save_gif, save_frames

ep = record_episode(inst.pts, plan, latency_s=1.0, mode="async")   # plan: assignment bitmask from your planner
save_gif(ep, "episode.gif")          # real-time animation
save_frames(ep, "frames.png")        # five snapshots side by side
```

<p align="center">
  <img src="docs/episode_frames.png" alt="Five snapshots of an episode: the robots follow the fallback, then switch to the plan" width="100%">
</p>

<p align="center"><sub>Dotted trails: the path driven before the plan arrived (greedy fallback). Solid trails: the path under the
plan. Waypoints turn grey once visited. In blocking mode the GIF also shows the robots idling while they wait. Generated by
<a href="examples/watch_episode.py"><code>examples/watch_episode.py</code></a> (needs the <code>viz</code> extra).</sub></p>

### Measure your own latency

The decision rule needs the latency of the service you will actually call. Time a few calls and ask the rule:

```python
from qloop.measure import measure, summarize, advise

samples = measure(backend, circuit, repeats=5)       # any QuantumBackend, including IBMLiveBackend
print(summarize(samples))                            # n, min, p10, median, mean, p90, max (seconds)
print(advise(samples, task_s=3.3, queue="parallel"))  # uses the median; quantile=0.9 plans for slow calls
```

or from the command line, offline or on a real device (the token comes from the environment, and every job goes through
the QPU-time budget ledger):

```
python -m qloop.measure --simulate 8.0 --jobs 3 --task-s 3.3
python -m qloop.measure --device ibm_marrakesh --jobs 5 --budget 60 --task-s 3.3 --csv latencies.csv
```

A queue on a shared plan can take minutes or more; each call is waited for in turn.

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
