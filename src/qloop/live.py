"""Asynchronous planner for the live control loop.

`LivePlanner` runs `backend.run()` in a background thread so the control loop keeps ticking while the call is pending.
It has the three methods `qloop.loopsim.run_episode_live` expects: `start()` (returns immediately), `poll()` (the plan once
the call has finished, else None) and `wait()` (blocks until it has). A failed call never hangs the loop; it simply
produces no plan, and the error text is kept in `error`.
"""
import logging
import threading
import time

log = logging.getLogger("qloop.live")


class LivePlanner:
    """Parameters
    ----------
    backend : any object with `run(circuit, shots, seed) -> RunResult` (a `QuantumBackend`, `IBMLiveBackend`, ...)
    circuit : the circuit to run
    decode  : function mapping the measured counts to the assignment the robots follow (an int whose bit i says which
              robot visits waypoint i), for example `lambda c: qloop.qaoa.best_by_true_cost(inst, c)`
    shots, seed : passed to the backend

    Attributes after the call: `result` (RunResult or None), `x` (decoded assignment or None), `error` (str or None),
    `latency_s` (wall-clock seconds from `start()` to the result)."""

    def __init__(self, backend, circuit, decode, shots=128, seed=None):
        self.backend, self.circuit, self.decode, self.shots, self.seed = backend, circuit, decode, shots, seed
        self._done = threading.Event()
        self.result = self.error = self.x = self.latency_s = None
        self._t0 = None

    def start(self):
        self._t0 = time.time()
        threading.Thread(target=self._work, daemon=True).start()

    def _work(self):
        log.info("call submitted to %s", self.backend.name)
        try:
            self.result = self.backend.run(self.circuit, self.shots, self.seed)
            self.x = self.decode(self.result.counts)
        except Exception as e:            # a failed call must not hang the loop; it just means no plan
            self.error = repr(e)
            self.x = None
        self.latency_s = time.time() - self._t0
        log.info("call returned after %.1f s%s", self.latency_s, f" (error {self.error})" if self.error else "")
        self._done.set()

    def poll(self):
        return self.x if self._done.is_set() else None

    def wait(self):
        self._done.wait()
        return self.x if self.x is not None else 0    # blocking mode with a failed call: any plan; flagged by `error`
