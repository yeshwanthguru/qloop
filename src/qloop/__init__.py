"""qloop: put a quantum (or any slow remote) planner inside a robot control loop and measure what its latency costs.

The package gives you
  * a backend interface that hides whether a circuit runs on an ideal simulator, a noisy simulator, an offline model of a
    real device, or a real IBM Quantum device (`QuantumBackend`, `AerIdealBackend`, `AerNoisyBackend`, `FakeDeviceBackend`,
    `IBMLiveBackend`), plus a `LatencyInjector` that adds modelled queue and shot latency to any of them;
  * a PyBullet control loop with blocking, asynchronous and lookahead integration of a slow planner (`qloop.loopsim`,
    `qloop.live`);
  * QAOA for two-robot waypoint assignment and classical baselines (`qloop.qaoa`, `qloop.classical`);
  * a function that turns a measured latency and task duration into an integration recommendation (`qloop.rule`).

`qloop.loopsim` needs the `robot` extra (PyBullet); `qloop.ibm_backend` and `qloop.device_backend` need the `ibm` extra.
"""
from .backend import QuantumBackend, RunResult
from .aer_backends import AerIdealBackend, AerNoisyBackend, LatencyInjector

__version__ = "0.1.0"
__all__ = ["QuantumBackend", "RunResult", "AerIdealBackend", "AerNoisyBackend", "LatencyInjector", "__version__"]
