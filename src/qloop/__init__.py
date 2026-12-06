"""qloop: put a quantum (or any slow remote) planner inside a robot control loop and measure what its latency costs.

The package gives you
  * a backend interface that hides whether a circuit runs on an ideal simulator, a noisy simulator, an offline model of a
    real device, or a real IBM Quantum device (`QuantumBackend`, `AerIdealBackend`, `AerNoisyBackend`, `FakeDeviceBackend`,
    `IBMLiveBackend`), plus a `LatencyInjector` that adds modelled queue and shot latency to any of them;
  * a PyBullet control loop with blocking, asynchronous and lookahead integration of a slow planner (`qloop.loopsim`,
    `qloop.live`);
  * QAOA for two-robot waypoint assignment and classical baselines (`qloop.qaoa`, `qloop.classical`);
  * a function that turns a measured latency and task duration into an integration recommendation (`qloop.rule`), and a
    tool that measures that latency on your own service (`qloop.measure`);
  * a scheduling model and a replay of measured latencies (`qloop.model`, `qloop.replay`), simulated-annealing and exact
    reference solutions (`qloop.classical`, `qloop.exact`);
  * a three-robot problem class (`qloop.three_robot`), optional GPU angle tuning (`qloop.gpu`) and Bloch-vector diagnostics
    (`qloop.bloch`);
  * an episode viewer that draws a recorded control-loop episode as a GIF or a strip of frames (`qloop.viz`).

`qloop.loopsim` needs the `robot` extra (PyBullet); `qloop.viz` also needs the `viz` extra (matplotlib); `qloop.ibm_backend` and `qloop.device_backend` need the `ibm` extra.
"""
from .backend import QuantumBackend, RunResult
from .aer_backends import AerIdealBackend, AerNoisyBackend, LatencyInjector

__version__ = "0.2.0"
__all__ = ["QuantumBackend", "RunResult", "AerIdealBackend", "AerNoisyBackend", "LatencyInjector", "__version__"]
