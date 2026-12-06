import time

from qloop import LatencyInjector, AerIdealBackend, RunResult
from qloop.circuits import bell
from qloop.live import LivePlanner


class _Slow:
    name = "slow"

    def __init__(self, delay):
        self.delay = delay

    def run(self, circuit, shots=128, seed=None):
        time.sleep(self.delay)
        return RunResult({"01": shots}, shots, self.name)


class _Broken:
    name = "broken"

    def run(self, circuit, shots=128, seed=None):
        raise RuntimeError("queue lost")


def test_poll_returns_none_until_done_then_the_plan():
    p = LivePlanner(_Slow(0.2), bell(), decode=lambda c: int(max(c, key=c.get), 2))
    p.start()
    assert p.poll() is None
    assert p.wait() == 1
    assert p.poll() == 1 and p.error is None and p.latency_s >= 0.2


def test_failed_call_does_not_hang_and_is_recorded():
    p = LivePlanner(_Broken(), bell(), decode=lambda c: 5)
    p.start()
    assert p.wait() == 0           # blocking mode falls back to an arbitrary plan
    assert p.poll() is None and "queue lost" in p.error


def test_real_sleep_latency_injector_is_seen_as_latency():
    be = LatencyInjector(AerIdealBackend(), latency_s=0.3, real_sleep=True)
    p = LivePlanner(be, bell(), decode=lambda c: int(max(c, key=c.get), 2), shots=64, seed=1)
    p.start()
    p.wait()
    assert p.latency_s >= 0.3
